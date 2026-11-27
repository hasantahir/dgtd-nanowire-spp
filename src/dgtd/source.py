"""
source.py — incident field of the swift electron and its switch-on.

Units: lengths in nm, time in nm/c, charge in units of e with
1/(4 pi eps0) = 1, so a field of 1 means e/(4 pi eps0 nm^2) = 1.44 V/nm.

Charge model (Zhao et al., Supplemental Sec. S7): a Gaussian charge
    rho(r) = Q / (sigma^3 pi^{3/2}) exp(-r^2 / sigma^2),
taken spherical in the electron's rest frame and moving at v along +z.
In the rest frame the field is radial with the enclosed-charge profile

    E'(r') = Q f(r'/sigma) / r'^2,
    f(u)   = erf(u) - (2/sqrt(pi)) u exp(-u^2),

and the Lorentz boost (r' = (dx, dy, gamma dz), E_perp = gamma E'_perp,
E_par = E'_par) gives in the lab frame

    E = Q gamma (dx, dy, dz) f(r'/sigma) / r'^3.

Far from the charge f -> 1 and this is the exact relativistic field of a
point charge. The earlier version replaced f/r'^3 by 1/(r'^2+sigma^2)^{3/2},
which is about 17% too weak at the wire surface (5 nm = sigma away).

Switch-on. The scattered-field run starts with the wire unpolarised. If the
incident field is applied at full strength at t = 0, the wire receives a
step that excites every plasmon frequency at once. With the electron 240 nm
away (the old 2 fs start) that step is ~1e-3 of the real excitation: about
1e-4.5 V/nm, the same level as the radiated wavefronts. Starting the
electron farther away and fading the field in smoothly removes it.
"""
import numpy as np

SQRT_PI = np.sqrt(np.pi)


def smootherstep(s):
    """C2 ramp 0 -> 1 on s in [0, 1] (6s^5 - 15s^4 + 10s^3)."""
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (s * (6.0 * s - 15.0) + 10.0)


def ramp_factor(t_sim, ramp_len):
    """Fade-in factor at simulation time t_sim (both in nm/c)."""
    if ramp_len <= 0:
        return 1.0
    return smootherstep(t_sim / ramp_len)


def make_incident_field(xm, ym, zm, *, v, x0, y0, sigma, q, t_center,
                        ramp_len=0.0, profile="gaussian", xp=np, erf=None):
    """
    Returns E_inc(t_sim) -> (Ex, Ey, Ez) at the points (xm, ym, zm).

    t_center : simulation time (nm/c) of closest approach (z_e = 0)
    ramp_len : fade-in duration (nm/c) from t_sim = 0
    profile  : "gaussian" (paper) or "plummer" (old regularisation)
    """
    if erf is None:
        from scipy.special import erf as _erf
        erf = _erf
    g = 1.0 / np.sqrt(1.0 - v * v)
    dx = xm - x0
    dy = ym - y0
    rho2 = dx * dx + dy * dy

    def E_inc(t_sim):
        z_e = v * (t_sim - t_center)
        dz = zm - z_e
        if profile == "gaussian":
            r2 = rho2 + (g * dz) ** 2
            r = xp.sqrt(r2)
            u = r / sigma
            f = erf(u) - (2.0 / SQRT_PI) * u * xp.exp(-u * u)
            # f/r^3 -> 4/(3 sqrt(pi) sigma^3) as r -> 0
            small = u < 1e-3
            coef = xp.where(small, 4.0 / (3.0 * SQRT_PI * sigma ** 3),
                            f / xp.maximum(r2 * r, 1e-300))
        elif profile == "plummer":
            coef = 1.0 / (rho2 + (g * dz) ** 2 + sigma ** 2) ** 1.5
        else:
            raise ValueError(f"unknown source profile {profile!r}")
        a = q * g * coef * ramp_factor(t_sim, ramp_len)
        return a * dx, a * dy, a * dz

    return E_inc
