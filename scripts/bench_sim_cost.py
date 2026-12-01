"""Cost of one round-trip simulation against the generated length (lookback + window) and the window length.

For each setting: waveforms per second through MBHBSimulatorFD._device_waveform, the time of each step of one chunk
(bbhx on the fine grid, irfft, cut + taper + rfft, heterodyne binning) and the peak GPU memory of the cupy pool.
The heterodyne noise factor is not built: only waveform generation is timed. Parameters are drawn from the box prior
of the config. Run alone on the GPU (slurm/bench_sim_cost.sbatch).

    python scripts/bench_sim_cost.py --datagen-config datagen_stage2_logMc5.25_delayfix_r5_het.yaml
"""
import argparse, copy, json, os, time
import numpy as np, cupy as cp, yaml
from pembhb import set_precision, ROOT_DIR
set_precision("float32")
from pembhb.simulator import MBHBSimulatorFD, F_GEN_MIN
from pembhb.heterodyne import Heterodyne
from lisatools.utils.constants import YRSID_SI

p = argparse.ArgumentParser()
p.add_argument("--datagen-config", required=True)
p.add_argument("--lookbacks", type=float, nargs="+", default=[0, 30, 90, 180, 290], help="days, at the config's window")
p.add_argument("--windows", type=float, nargs="+", default=[7, 15, 34, 50], help="days, at the config's lookback")
p.add_argument("--chunks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64], help="td.chunk values (waveforms per bbhx call) at the config's lookback and window")
p.add_argument("--n", type=int, default=192, help="waveforms per throughput pass (a multiple of every chunk)")
p.add_argument("--reps", type=int, default=20, help="repeats of the per-step timing")
p.add_argument("--out", default=None, help="json file for the table")
a = p.parse_args()

C = yaml.safe_load(open(os.path.join(ROOT_DIR, "configs", a.datagen_config)))
W = C["waveform_params"]
het_conf = W["td"].pop("heterodyne", None)
HET = Heterodyne.load(os.path.expandvars(het_conf["file"])) if het_conf else None
WIN0, LOOK0, CHUNK0 = W["duration"] * 7, W["td"]["lookback_days"], W["td"].get("chunk", 8)
T_END = W["t_obs_start"] + WIN0

pool = cp.get_default_memory_pool()
peak = [0]


def _alloc(n):
    m = pool.malloc(n)
    peak[0] = max(peak[0], pool.used_bytes())
    return m


cp.cuda.set_allocator(_alloc)
sync = cp.cuda.Stream.null.synchronize


def steps(sim, z):
    """Seconds of each step for one chunk (the body of td_signal, split at the irfft)."""
    xp = sim.xp
    n = sim.n_gen
    f = np.fft.rfftfreq(n, sim.dt)
    band = np.flatnonzero(f >= F_GEN_MIN)
    kw = dict(sim.waveform_kwargs, freqs=xp.asarray(f[band]), t_obs_start=sim.t_gen_start_SI / YRSID_SI)
    sync(); t0 = time.perf_counter()
    h = sim.wfd(*z.copy(), **kw)[:, sim.channels_idx]
    sync(); t1 = time.perf_counter()
    H = xp.zeros(h.shape[:2] + (f.size,), dtype=complex)
    H[..., xp.asarray(band)] = h * xp.exp(2j * np.pi * xp.asarray(f[band]) * sim.t_gen_start_SI)
    x = xp.fft.irfft(H, n=n, axis=-1) / sim.dt
    sync(); t2 = time.perf_counter()
    X = sim.cut_to_fd(x)
    sync(); t3 = time.perf_counter()
    if sim.het is not None:
        sim.het.bin(X)
    sync(); t4 = time.perf_counter()
    return t1 - t0, t2 - t1, t3 - t2, t4 - t3


def run(look, win, chunk):
    c = copy.deepcopy(C)
    w = c["waveform_params"]
    w["duration"], w["t_obs_start"] = win / 7, T_END - win
    w["td"]["lookback_days"], w["td"]["chunk"] = look, chunk
    sim = MBHBSimulatorFD(c, sampler_init_kwargs={"prior_bounds": c["prior"], "spin_param_basis": c.get("spin_param_basis", "chi1chi2")},
                          seed=0, n_freq_bins=w.get("n_freq_bins", 4096), freq_spacing=w.get("freq_spacing", "linear"))
    sim.het = HET if win == WIN0 else None          # the bins belong to the config's window
    z = np.asarray(sim.sampler.sample(a.n, sim.t_obs_end_SI)[0])
    sim._device_waveform(z[:, :chunk]); sync()      # FFT plans, kernels
    pool.free_all_blocks(); peak[0] = 0
    rate = []
    for _ in range(3):
        t = time.perf_counter(); out = sim._device_waveform(z); sync(); rate.append(a.n / (time.perf_counter() - t)); del out
    gb = peak[0] / 2**30
    S = np.array([steps(sim, z[:, :chunk]) for _ in range(a.reps)]) / chunk * 1e3      # ms per waveform
    row = dict(lookback_d=look, window_d=win, generated_d=look + win, chunk=chunk, n_gen=int(sim.n_gen), n_cut=int(sim.n_time),
               fine_bins=int(sim.fine_freqs.size), binned=sim.het is not None, per_s=[round(r, 2) for r in rate],
               ms_bbhx=S[:, 0].min(), ms_irfft=S[:, 1].min(), ms_cut_rfft=S[:, 2].min(), ms_bin=S[:, 3].min(),
               ms_steps_median=float(np.median(S.sum(1))), peak_pool_gb=gb)
    print(f"lookback {look:4.0f} d | window {win:3.0f} d | generated {look + win:4.0f} d | chunk {chunk} | n_gen {sim.n_gen:8d} | n_cut {sim.n_time:8d} | "
          f"{max(rate):6.1f} waveforms/s (passes {' '.join(f'{r:.1f}' for r in rate)}) | per waveform, best of {a.reps}: bbhx {row['ms_bbhx']:6.2f}  irfft {row['ms_irfft']:5.2f}  "
          f"cut+rfft {row['ms_cut_rfft']:5.2f}  bin {row['ms_bin']:5.2f} ms (median of the sum {row['ms_steps_median']:6.2f}) | peak pool {gb:5.2f} GB", flush=True)
    del sim
    cp.fft.config.get_plan_cache().clear()          # plans hold work areas in the pool
    pool.free_all_blocks()
    return row


print(f"config {a.datagen_config}: window {WIN0:.0f} d, lookback {LOOK0:.0f} d, chunk {CHUNK0}, dt {W['td']['dt']} s, "
      f"heterodyne {'%d bins' % HET.n_bins if HET is not None else 'none'}; GPU {cp.cuda.runtime.getDeviceCount()} x, "
      f"free {cp.cuda.Device().mem_info[0] / 2**30:.1f} of {cp.cuda.Device().mem_info[1] / 2**30:.1f} GB")
rows = [run(LOOK0, WIN0, CHUNK0)]
rows += [run(l, WIN0, CHUNK0) for l in a.lookbacks if l != LOOK0]
rows += [run(LOOK0, w, CHUNK0) for w in a.windows if w != WIN0]
for k in a.chunks:
    if k == CHUNK0:
        continue
    try:
        rows.append(run(LOOK0, WIN0, k))
    except cp.cuda.memory.OutOfMemoryError:
        print(f"chunk {k}: out of GPU memory", flush=True)
        cp.fft.config.get_plan_cache().clear(); pool.free_all_blocks()
rows.append(run(LOOK0, WIN0, CHUNK0))               # again at the end: drift of the timings
if a.out:
    json.dump(rows, open(a.out, "w"), indent=1)
    print("wrote", a.out)
