"""Round-to-round ring reuse (streaming.plan_reuse): row integrity and the distribution of the new ring."""
import numpy as np
import pytest
import torch
from scipy import stats

from pembhb.mask_truncation import MaskRejectSampler, proposal_contains
from pembhb.sampler import UniformSampler
from pembhb.streaming import Producer, RingBuffer, plan_reuse

PRIOR = {"logMchirp": [5.0, 6.0], "q": [1.0, 4.0], "chi1": [-0.5, 0.5], "chi2": [-0.5, 0.5],
         "dist": [10.0, 20.0], "phi": [0.0, 2 * np.pi], "cosinc": [-1.0, 1.0],
         "lambda": [0.0, 2 * np.pi], "sinbeta": [-1.0, 1.0], "psi": [0.0, np.pi], "Deltat": [-1.0, 1.0]}
N_BUF, M = 4, 3000


class FakeSim:
    """wave_fd encodes the parameters, so a row whose fields got separated is detectable."""
    t_obs_end_SI = 0.0

    def __init__(self, sampler):
        self.sampler = sampler

    def sample(self, n, keep_on_gpu=True):
        _, tmnre = self.sampler.sample(n, self.t_obs_end_SI)
        return {"parameters": tmnre, "wave_fd": self.wave(torch.as_tensor(tmnre.T, dtype=torch.float32))}

    @staticmethod
    def wave(params):
        return torch.complex(params[:, :4], params[:, 4:8]).reshape(-1, 2, 2)


def make_ring():
    return RingBuffer(N_BUF, M, {"wave_fd": (2, 2), "params": (11,)},
                      {"wave_fd": torch.complex64, "params": torch.float32}, host_fields=("params",))


def new_round(ring, old_sampler, new_sampler):
    plan = plan_reuse(ring, old_sampler, new_sampler, 0.0, move_chunk=700)
    ring.restart()
    producer = Producer(ring, FakeSim(new_sampler), gen_batch_size=250, plan=plan)
    producer.fill_first_planned()
    assert len(ring.valid_buffers()) == 1
    for j in list(producer._todo):
        producer._fill_planned(j)
    return plan, producer


def ring_params(ring):
    return torch.cat(ring.fields["params"]).numpy().T.astype(np.float64)


@pytest.mark.parametrize("new_logm", [[[5.2, 5.5]], [[5.3, 5.4], [5.6, 5.9]], [[4.9, 5.3]]],
                         ids=["nested", "two_intervals", "not_nested"])
def test_reuse_gives_the_new_proposal(new_logm):
    old = UniformSampler(PRIOR, rng=np.random.default_rng(0))
    ring = make_ring()
    Producer(ring, FakeSim(old)).seed_fill_all()
    before = {tuple(r) for r in torch.cat(ring.fields["params"]).numpy().round(6).tolist()}

    new_prior = dict(PRIOR, logMchirp=[min(a for a, _ in new_logm), max(b for _, b in new_logm)],
                     Deltat=[-0.5, 0.25])
    new = MaskRejectSampler(new_prior, {0: new_logm, 10: [[-0.5, 0.25]]}, [], rng=np.random.default_rng(1),
                            spin_param_basis="chi1chi2")
    plan, producer = new_round(ring, old, new)

    assert ring.valid_buffers() == list(range(N_BUF))
    assert plan["n_reused"] + plan["n_fresh"] == N_BUF * M == plan["n_reused"] + producer.n_planned
    p = ring_params(ring)
    assert proposal_contains(new, p).all()
    # every row is intact: its waveform still belongs to its parameters
    wave = torch.cat(ring.fields["wave_fd"])
    assert torch.equal(wave, FakeSim.wave(torch.cat(ring.fields["params"])))
    # the carried rows are old simulations, and all of them lie where both proposals overlap
    carried = np.array([tuple(r) in before for r in torch.cat(ring.fields["params"]).numpy().round(6).tolist()])
    assert carried.sum() == plan["n_reused"] > 0
    assert proposal_contains(old, p[:, carried]).all()
    # logMchirp and Deltat are uniform over the NEW support, including any part outside the old one
    widths = np.array([b - a for a, b in new_logm])
    edges = np.concatenate([[0.0], np.cumsum(widths)]) / widths.sum()
    u = np.empty(p.shape[1])
    for k, (a, b) in enumerate(new_logm):
        sel = (p[0] >= a) & (p[0] <= b)
        u[sel] = edges[k] + (p[0, sel] - a) / (b - a) * (edges[k + 1] - edges[k])
    assert stats.kstest(u, "uniform").pvalue > 1e-3
    assert stats.kstest((p[10] + 0.5) / 0.75, "uniform").pvalue > 1e-3
    # dist keeps its volumetric density
    assert stats.kstest((p[4] ** 3 - 1e3) / 7e3, "uniform").pvalue > 1e-3
    if new_logm == [[4.9, 5.3]]:        # the part outside the old box is populated at the right rate
        assert abs((p[0] < 5.0).mean() - 0.25) < 0.02


def test_unfinished_buffer_is_not_reused():
    old = UniformSampler(PRIOR, rng=np.random.default_rng(0))
    ring = make_ring()
    Producer(ring, FakeSim(old)).seed_fill_all()
    ring._valid[2] = False            # as left by a planned fill that the round end interrupted
    marked = {tuple(r) for r in ring.fields["params"][2].numpy().round(6).tolist()}
    new = MaskRejectSampler(PRIOR, {0: [[5.2, 5.8]]}, [], rng=np.random.default_rng(1), spin_param_basis="chi1chi2")
    new_round(ring, old, new)
    after = {tuple(r) for r in torch.cat(ring.fields["params"]).numpy().round(6).tolist()}
    assert not (marked & after)


def test_readers_wait_for_valid_buffers():
    ring = make_ring()
    Producer(ring, FakeSim(UniformSampler(PRIOR, rng=np.random.default_rng(0)))).seed_fill_all()
    ring.restart()
    ring.commit_fill(3)
    assert [ring.next_readable() for _ in range(3)] == [3, 3, 3]
