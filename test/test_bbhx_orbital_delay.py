"""The SSB -> LISA orbital delay must enter the bbhx response once (INSTALL.md, patch 2c)."""
import numpy as np
from bbhx.utils.constants import AU_SI, C_SI, PC_SI, YRSID_SI, Omega0

from pembhb.simulator import setup_bbhx


def test_orbital_delay_counted_once():
    wfd = setup_bbhx("cpu")
    f = np.linspace(2e-3, 4e-3, 400)
    t_ref = 4.5 * 86400.0
    two = np.ones(2)
    #          m1         m2         chi1     chi2     distance             phi      f_ref    inc        lam                    beta     psi      t_ref
    params = [3e5 * two, 1e5 * two, 0 * two, 0 * two, 1e10 * PC_SI * two, 0 * two, 0 * two, 1.0 * two, np.array([0.0, np.pi]), 0 * two, 1.0 * two, t_ref * two]
    h = wfd(*params, freqs=f, modes=[(2, 2)], direct=True, fill=True, compress=True, squeeze=False, length=1024,
            t_obs_start=0.0, t_obs_end=7 * 86400.0 / YRSID_SI)[:, 0]
    delay = -np.polyfit(f, np.unwrap(np.angle(h[0] / h[1])), 1)[0] / (2 * np.pi)
    expected = -2 * AU_SI / C_SI * np.cos(Omega0 * t_ref)  # k.p0/c at lam = 0 minus lam = pi; unpatched bbhx gives twice this
    assert abs(delay - expected) < 10.0, f"delay {delay:.1f} s, expected {expected:.1f} s"
