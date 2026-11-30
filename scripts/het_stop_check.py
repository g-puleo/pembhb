"""Stage-1 stopping check: what the stage-2 heterodyne would lose if stage 1 stopped after a given round.

Per round N of a stage-1 run (prior_after_round_N.yaml + truncation_round_N.npz), on the fine stage-2 config:
  reference  h_fid = one draw from the truncated region (never the injection)
  bins       equal summed drift of h / h_fid, drift = max over --n-drift draws of the region (as build_heterodyne.py --masks)
  test       --n-test other draws h: r_bar = het.bin(h), h_rec = r_bar_b h_fid inside bin b (0 outside the binned span),
             <dh|dh> = sum |h - h_rec|^2 w over the whole fine grid
  --n-fisher on the first test draws: sticks v_j = h(theta + s_j e_j) - h(theta - s_j e_j), steps s_j set so that <v_j|v_j> ~ 1;
             G = <v_i|v_j> and G_lost = <dv_i|dv_j> (dv = part of v the bins drop); lost fraction of parameter j = G_lost_jj / G_jj
Writes OUT/round_N.npz and prints the timings.

    PYTHONPATH=src python scripts/het_stop_check.py --config /data/gpuleo/mbhb/stage_obs_delayfix/logMc5.25/datagen_full.yaml \
        --run-dir /data/gpuleo/mbhb/leonardo_fetch/2026/11/27/channelizedmlp_stage1_logMc5.25_delayfix --rounds 5 --out DIR
"""
import argparse
import copy
import os
import time

import numpy as np
import yaml

from pembhb import set_precision

set_precision("float64")
import cupy as cp  # noqa: E402

from pembhb.heterodyne import Heterodyne, bins_from_drift  # noqa: E402
from pembhb.mask_truncation import MaskRejectSampler, load_truncation  # noqa: E402
from pembhb.sampler import UniformSampler  # noqa: E402
from pembhb.simulator import MBHBSimulatorFD  # noqa: E402
from pembhb.utils import ordered_prior_keys  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--config", required=True, help="fine (not heterodyned) stage-2 datagen config")
p.add_argument("--run-dir", default=None, help="stage-1 run directory (not needed for round 0)")
p.add_argument("--rounds", type=int, nargs="+", required=True, help="0 = the prior box of the config, no truncation")
p.add_argument("--n-bins", type=int, default=16000)
p.add_argument("--n-drift", type=int, default=500)
p.add_argument("--n-test", type=int, default=500)
p.add_argument("--fid-seed", type=int, default=0)
p.add_argument("--n-fisher", type=int, default=0, help="test draws on which the lost fraction of the derivative sticks is computed")
p.add_argument("--chunk", type=int, default=None, help="td.chunk override")
p.add_argument("--prior-sidecar", default=None, help="simulation_round_1.yaml of a run: its prior box replaces the one of --config")
p.add_argument("--out", required=True)
args = p.parse_args()

conf = yaml.safe_load(open(args.config))
if args.prior_sidecar:
    conf["prior"] = yaml.safe_load(open(args.prior_sidecar))["sampler_init_kwargs"]["prior_bounds"]
if args.chunk:
    conf["waveform_params"]["td"]["chunk"] = args.chunk
t0 = time.time()
sim = MBHBSimulatorFD(copy.deepcopy(conf), sampler_init_kwargs={"prior_bounds": conf["prior"], "spin_param_basis": conf["spin_param_basis"]})
keys = ordered_prior_keys(sim.sampler.spin_param_basis)
w = cp.asarray(4 * sim.df / sim.asd ** 2)
B = sim.chunk
inj = np.array([[float(conf["injection"][k])] for k in keys])
box = np.array([conf["prior"][k] for k in keys], dtype=float)
nd = len(keys)
print(f"simulator: {sim.freqs.size} fine bins {sim.freqs[0]:.3e}-{sim.freqs[-1]:.3e} Hz, chunk {B}, built in {time.time() - t0:.1f} s", flush=True)
os.makedirs(args.out, exist_ok=True)


def waves(bb):
    for j in range(0, bb.shape[1], B):
        for h in sim._device_waveform(bb[:, j:j + B]):
            yield h


for rnd in args.rounds:
    kw = dict(dist_uniform_in_volume=conf.get("prior_dist_volumetric", True), spin_param_basis=conf["spin_param_basis"])
    if rnd:
        y = os.path.join(args.run_dir, f"prior_after_round_{rnd}.yaml")
        saved = load_truncation(y, y.replace("prior_after_round_", "truncation_round_").removesuffix(".yaml") + ".npz")

    def sampler(seed):
        if not rnd:
            return UniformSampler(prior_bounds=conf["prior"], rng=np.random.default_rng(seed), **kw)
        return MaskRejectSampler(prior_bounds=saved["prior"], intervals_1d=saved["intervals_1d"], masks_2d=saved["masks_2d"],
                                 rng=np.random.default_rng(seed), round_idx=rnd, **kw)

    t = {}
    t0 = time.time()
    bb, th = sampler(args.fid_seed).sample(args.n_drift + 1, sim.t_obs_end_SI)
    h_fid = next(waves(bb[:, :1]))
    support = cp.all(cp.abs(h_fid) > 0, axis=0)
    i0 = int(cp.argmax(support))
    assert bool(support[i0:].all()), "h_fid has zeros above its low-f edge"
    dl = cp.zeros(h_fid.shape[1] - i0 - 1)
    for h in waves(bb[:, 1:]):
        r = h[:, i0:] / h_fid[:, i0:]
        step = cp.nan_to_num(cp.abs(cp.log(r[:, 1:] / r[:, :-1])), nan=0.0, posinf=0.0)
        dl = cp.maximum(dl, step.max(axis=0))
    t["drift"] = time.time() - t0
    t0 = time.time()
    edges, eps = bins_from_drift(cp.asnumpy(dl), args.n_bins)
    het = Heterodyne.from_fiducial(edges + i0, cp.asnumpy(h_fid), cp.asnumpy(w), sim.freqs, sim.df, eps)
    which = cp.asarray(np.repeat(np.arange(het.n_bins), np.diff(het.edges)))
    lo, hi = int(het.edges[0]), int(het.edges[-1])
    t["bins"] = time.time() - t0

    def sideways(h):
        d = h.copy()
        d[:, lo:hi] -= het.bin(h)[:, which] * h_fid[:, lo:hi]
        return d

    def lost(h):
        """<dh|dh>, <h|h>, and the part of <dh|dh> from fine bins outside the binned span."""
        d = sideways(h)
        outside = float((cp.abs(d[:, :lo]) ** 2 * w[:, :lo]).sum() + (cp.abs(d[:, hi:]) ** 2 * w[:, hi:]).sum())
        return float((cp.abs(d) ** 2 * w).sum()), float((cp.abs(h) ** 2 * w).sum()), outside

    def gram(V):
        A = cp.stack([v.ravel() for v in V])
        return cp.asnumpy((A.conj() * w.ravel()) @ A.T).real

    def sticks(theta, target=1.0):
        step = 1e-7 * (box[:, 1] - box[:, 0])
        j = np.arange(nd)
        for _ in range(3):
            pts = np.repeat(theta[:, None], 2 * nd, axis=1)
            pts[j, 2 * j] += step
            pts[j, 2 * j + 1] -= step
            pts = np.clip(pts, box[:, :1], box[:, 1:])
            hs = [h.copy() for h in waves(sim.sampler.samples_to_bbhx_input(pts, sim.t_obs_end_SI))]
            V = [hs[2 * i] - hs[2 * i + 1] for i in range(nd)]
            n2 = np.array([float((cp.abs(v) ** 2 * w).sum()) for v in V])
            used, step = step, step * np.sqrt(target / n2)
        return V, used, n2

    t0 = time.time()
    bb_t, th_t = sampler(args.fid_seed + 1000).sample(args.n_test, sim.t_obs_end_SI)
    res = np.array([lost(h) for h in waves(bb_t)])
    t["test"] = time.time() - t0
    res_inj = lost(next(waves(sim.sampler.samples_to_bbhx_input(inj.copy(), sim.t_obs_end_SI))))
    if args.n_fisher:
        assert np.allclose(sim.sampler.samples_to_bbhx_input(th_t[:, :2], sim.t_obs_end_SI), bb_t[:, :2], rtol=1e-12, atol=0)
        t0 = time.time()
        G, Gl, steps, norms = [], [], [], []
        for i in range(args.n_fisher):
            V, s_used, n2 = sticks(th_t[:, i])
            G.append(gram(V)); Gl.append(gram([sideways(v) for v in V])); steps.append(s_used); norms.append(n2)
            del V
        G, Gl, norms = np.array(G), np.array(Gl), np.array(norms)
        fj = np.einsum("njj->nj", Gl) / np.einsum("njj->nj", G)
        print(f"  lost fraction of the derivative sticks on {args.n_fisher} draws ({time.time() - t0:.1f} s); <v|v> reached {norms.min():.3g}-{norms.max():.3g}")
        for k, col in zip(keys, fj.T):
            print(f"    {k:10s} median {np.median(col):.3g}  90% {np.percentile(col, 90):.3g}  99% {np.percentile(col, 99):.3g}  max {col.max():.3g}", flush=True)
        np.savez(os.path.join(args.out, f"fisher_round_{rnd}.npz"), keys=np.array(keys), theta=th_t[:, :args.n_fisher], theta_fid=th[:, 0],
                 G=G, G_lost=Gl, steps=np.array(steps), norms=norms, eps=eps)
    dd = res[:, 0]
    q = np.percentile(dd, [50, 90, 99, 100])
    print(f"round {rnd}: {het.n_bins} bins from {sim.freqs[i0]:.3e} Hz, eps {eps:.4f}, reference SNR {np.sqrt(het.B.sum()):.1f}\n"
          f"  <dh|dh> over {args.n_test} draws: median {q[0]:.3g}, 90% {q[1]:.3g}, 99% {q[2]:.3g}, max {q[3]:.3g}; "
          f"median <h|h> {np.median(res[:, 1]):.3g}; outside the span: max {res[:, 2].max():.3g}; injection {res_inj[0]:.3g}\n"
          f"  time: drift ({args.n_drift + 1} waveforms) {t['drift']:.1f} s, bins {t['bins']:.1f} s, test ({args.n_test} waveforms) {t['test']:.1f} s", flush=True)
    np.savez(os.path.join(args.out, f"round_{rnd}.npz"), keys=np.array(keys), theta_fid=th[:, 0], theta_test=th_t, dd=dd, hh=res[:, 1],
             outside=res[:, 2], inj=np.array(res_inj), eps=eps, edges=het.edges, het_freqs=het.freqs, f0=sim.freqs[i0],
             time_drift=t["drift"], time_bins=t["bins"], time_test=t["test"], n_drift=args.n_drift)
    del h_fid, dl, which
    cp.get_default_memory_pool().free_all_blocks()
