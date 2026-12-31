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
                        ramp_len=0.0, profile="gaussian", theta_deg=0.0,
                        xp=np, erf=None):
    """
    Returns E_inc(t_sim) -> (Ex, Ey, Ez) at the points (xm, ym, zm).

    Supports oblique incidence in the xz-plane tilted by angle `theta_deg`
    from +z toward +x:
        v_hat = (sin(theta), 0, cos(theta)),
        r_e(t) = (x0 + s_e sin(theta), y0, s_e cos(theta)),  s_e = v (t - t_center).
    Reduces identically to normal incidence along +z when theta_deg == 0.0.

    t_center  : simulation time (nm/c) of closest approach (s_e = 0)
    ramp_len  : fade-in duration (nm/c) from t_sim = 0
    profile   : "gaussian" (paper) or "plummer" (old regularisation)
    theta_deg : angle of incidence in degrees in the xz-plane (0 = normal)
    """
    if erf is None:
        from scipy.special import erf as _erf
        erf = _erf
    g = 1.0 / np.sqrt(1.0 - v * v)
    th = np.deg2rad(float(theta_deg))
    sin_th = float(np.sin(th))
    cos_th = float(np.cos(th))

    dx0 = xm - x0
    dy = ym - y0
    dt = dx0.dtype
    s_th = dt.type(sin_th) if hasattr(dt, 'type') else sin_th
    c_th = dt.type(cos_th) if hasattr(dt, 'type') else cos_th

    s_perp = dx0 * c_th - zm * s_th
    s_par0 = dx0 * s_th + zm * c_th
    rho2 = s_perp * s_perp + dy * dy

    g_val = dt.type(g) if hasattr(dt, 'type') else float(g)
    inv_sig = dt.type(1.0 / sigma) if hasattr(dt, 'type') else float(1.0 / sigma)
    two_over_spi = dt.type(2.0 / SQRT_PI) if hasattr(dt, 'type') else float(2.0 / SQRT_PI)
    c_small = dt.type(4.0 / (3.0 * SQRT_PI * sigma ** 3)) if hasattr(dt, 'type') else float(4.0 / (3.0 * SQRT_PI * sigma ** 3))
    eps_r3 = dt.type(1e-30) if dt == np.float32 else dt.type(1e-300)
    u_thr = dt.type(1e-3)
    sig2 = dt.type(sigma * sigma)

    def E_inc(t_sim):
        s_e = dt.type(v * (t_sim - t_center))
        s_par = s_par0 - s_e
        gs = g_val * s_par
        if profile == "gaussian":
            r2 = rho2 + gs * gs
            r = xp.sqrt(r2)
            u = r * inv_sig
            erf_u = erf(u)
            if erf_u.dtype != dt:
                erf_u = erf_u.astype(dt)
            f = erf_u - two_over_spi * u * xp.exp(-u * u)
            # f/r^3 -> 4/(3 sqrt(pi) sigma^3) as r -> 0
            small = u < u_thr
            coef = xp.where(small, c_small, f / xp.maximum(r2 * r, eps_r3))
        elif profile == "plummer":
            coef = (rho2 + gs * gs + sig2) ** dt.type(-1.5)
        else:
            raise ValueError(f"unknown source profile {profile!r}")
        a = dt.type(q * g * ramp_factor(t_sim, ramp_len)) * coef
        if sin_th == 0.0:
            return a * dx0, a * dy, a * s_par
        dx = s_perp * c_th + s_par * s_th
        dz = -s_perp * s_th + s_par * c_th
        return a * dx, a * dy, a * dz

    return E_inc
