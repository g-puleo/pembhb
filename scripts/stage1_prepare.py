"""Stage-1 datagen configs from the stage-0 boxes of the pipeline observations.

Per source directory (logMc*/, with datagen_8d.yaml and stage0.json from specqr_apply_obs.py): native bbhx with the tapered
noise of the 8-day cut, on the band
  f_min = 1.1 * 2 * f22_Newt(tau at the end of the start taper; lightest mass, earliest merger)
  f_max = 2.5 * f_cut(lightest mass, q = 1)
with the 99.99% (chirp mass, merger time) box of stage 0 as the prior of those two parameters and the
full prior for the others. Deltat stays relative to the end of the 8-day window, as stage 0 gives it. Writes
configs/datagen_stage1_logMc<m>[_VARIANT].yaml.

    PYTHONPATH=src python scripts/stage1_prepare.py /data/gpuleo/mbhb/stage_obs_m8h
    PYTHONPATH=src python scripts/stage1_prepare.py /data/gpuleo/mbhb/stage_obs_delayfix delayfix
"""
import glob
import json
import os
import sys

import numpy as np
import yaml

from pembhb import ROOT_DIR
from pembhb.simulator import ajith_transition_frequencies

MTSUN, DAY = 4.925490947e-6, 86400.0
variant = "_" + sys.argv[2] if len(sys.argv) > 2 else ""
for d in sorted(glob.glob(os.path.join(sys.argv[1], "logMc*")), key=lambda d: float(d.split("logMc")[1])):
    conf = yaml.safe_load(open(os.path.join(d, "datagen_8d.yaml")))
    st0 = json.load(open(os.path.join(d, "stage0.json")))
    assert st0["trusted"], f"{d}: stage 0 vetoed this event (no fit or short track)"
    box = st0["intervals"]["99.99% mass+time"]
    (lo, hi), (dt_lo, dt_hi) = box["logMchirp"], box["Deltat"]
    wp, inj = conf["waveform_params"], conf["injection"]
    td = wp["td"]
    T = wp["duration"] * 7 * DAY
    tau = T + dt_lo * DAY - td["taper_days"] * DAY
    f_min = 2.2 * (5 / tau) ** 0.375 * (10 ** lo * MTSUN) ** -0.625 / (8 * np.pi)
    m = 10 ** lo * 2 ** 0.2
    f_max = 2.5 * float(ajith_transition_frequencies(m, m)["f_cut"])
    wp["fmin"] = float(f"{f_min:.6g}")
    wp["td"] = {"dt": td["dt"], "round_trip": False, "taper_days": td["taper_days"],
                "taper_days_end": td["taper_days_end"], "bbhx_length": td["bbhx_length"]}
    if f_max < 0.5 / td["dt"]:
        wp["td"]["fmax"] = float(f"{f_max:.6g}")
    conf["prior"]["logMchirp"] = [round(lo, 6), round(hi, 6)]
    conf["prior"]["Deltat"] = [round(dt_lo, 6), round(dt_hi, 6)]
    name = f"datagen_stage1_{os.path.basename(d)}{variant}.yaml"
    head = (f"# Stage 1 of the pipeline observation {d}: native bbhx + tapered noise on the band from the stage-0\n"
            f"# 99.99% (logMchirp, Deltat) box (scripts/stage1_prepare.py). Other parameters: full prior.\n")
    open(os.path.join(ROOT_DIR, "configs", name), "w").write(head + yaml.safe_dump(conf, sort_keys=False))
    n = int((min(f_max, 0.5 / td["dt"]) - f_min) * T)
    print(f"{name}: logMchirp [{lo:.4f}, {hi:.4f}], Deltat [{dt_lo:.4f}, {dt_hi:.4f}] d, band {f_min:.3e} - {min(f_max, 0.1):.3e} Hz (~{n} bins)")
