"""Exactness of the Cholesky binned-noise draw (HeterodynedNoise on CUDA). Run once per heterodyne file.

  python scripts/check_binned_noise.py configs/datagen_maskzero_rt_84d_het_injf10.yaml [--n 20000]

1. Statistical: fine-grid draws, whitened with L, must be N(0, I): tests the covariance and the build.
2. Pathwise: the float32 draw against a float64 product with the same xi: tests the arithmetic.
Exit code 1 if a check fails.
"""
import argparse
import sys

import numpy as np
import torch

from pembhb import set_precision

set_precision("float32")
from pembhb.simulator import MBHBSimulatorFD  # noqa: E402
from pembhb.utils import read_config  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("datagen_config")
p.add_argument("--n", type=int, default=20000, help="fine-grid draws for the statistical test")
p.add_argument("--n-path", type=int, default=256)
args = p.parse_args()

conf = read_config(args.datagen_config)
wp = conf["waveform_params"]
sim = MBHBSimulatorFD(conf, sampler_init_kwargs={"prior_bounds": conf["prior"], "spin_param_basis": conf["spin_param_basis"]},
                      seed=0, n_freq_bins=wp.get("n_freq_bins", 4096), freq_spacing=wp.get("freq_spacing", "linear"))
nm, dev = sim.noise_model, torch.device("cuda")
L = [l.double() for l in nm._factor(dev)]
n_ch, D = len(L), L[0].shape[0]
ok = True


def verdict(name, value, limit):
    global ok
    good = value <= limit
    ok &= good
    print(f"  {name:44s} {value:10.3g}   limit {limit:.3g}   {'ok' if good else 'FAIL'}")


# 1. statistical: u = L^-1 r for fine-grid draws (float64 selects the fine path)
g = torch.Generator(device=dev).manual_seed(1)
n = args.n
s1 = torch.zeros(n_ch, D, dtype=torch.float64, device=dev)
s2, s4, lag = torch.zeros_like(s1), torch.zeros_like(s1), torch.zeros(n_ch, 4, D, dtype=torch.float64, device=dev)
cross = torch.zeros(D, dtype=torch.float64, device=dev)
for i in range(0, n, 500):
    r = nm.draw(min(500, n - i), dev, torch.float64, g)                       # (b, C, N) complex
    r = torch.view_as_real(r).reshape(r.shape[0], n_ch, D)
    u = torch.stack([torch.linalg.solve_triangular(L[c], r[:, c].T, upper=False).T for c in range(n_ch)], 1)
    s1 += u.sum(0); s2 += (u ** 2).sum(0); s4 += (u ** 4).sum(0)
    for k, d in enumerate((1, 2, 10, 100)):
        lag[:, k, :D - d] += (u[..., :-d] * u[..., d:]).sum(0)
    if n_ch > 1:
        cross += (u[:, 0] * u[:, 1]).sum(0)
n_comp = n_ch * D
zmax = float(np.sqrt(2 * np.log(n_comp)) + 1.5)       # max |z| of n_comp unit normals stays below this
print(f"[1] statistical: {n} fine-grid draws whitened with L ({n_ch} channels x {D} real components)")
verdict("chi2/dof - 1, in sigma", abs(float(s2.sum()) / (n * n_comp) - 1) / np.sqrt(2 / (n * n_comp)), 4)
verdict("max |mean| per component, in sigma", float((s1 / n).abs().max()) * np.sqrt(n), zmax)
verdict("max |var - 1| per component, in sigma", float((s2 / n - 1).abs().max()) * np.sqrt(n / 2), zmax + 1)
verdict("max |corr| at lags 1, 2, 10, 100, in sigma", float((lag / n).abs().max()) * np.sqrt(n), zmax + 0.5)
if n_ch > 1:
    verdict("max |corr| between channels, in sigma", float((cross / n).abs().max()) * np.sqrt(n), zmax)
verdict("mean excess kurtosis, in sigma", abs(float((s4 / n).mean()) - 3) / np.sqrt(96 / (n * n_comp)), 4)

# 2. pathwise: same xi through the float32 draw and a float64 product
g.manual_seed(2)
xi = torch.randn(args.n_path, n_ch, D, device=dev, generator=g)
g.manual_seed(2)
r32 = torch.view_as_real(nm.draw(args.n_path, dev, torch.float32, g)).reshape(args.n_path, n_ch, D).double()
err = torch.stack([torch.linalg.solve_triangular(L[c], (r32[:, c] - xi[:, c].double() @ L[c].T).T, upper=False)
                   for c in range(n_ch)])
print(f"[2] pathwise: float32 draw vs float64, {args.n_path} draws, error in noise units per component")
verdict("rms", float(err.pow(2).mean().sqrt()), 1e-5)
verdict("max", float(err.abs().max()), 1e-3)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
