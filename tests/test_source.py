"""
Incident field of the electron (source.py).
"""
import numpy as np
from scipy.special import erf

from dgtd.source import make_incident_field, ramp_factor

V = 0.4
G = 1/np.sqrt(1 - V**2)


def _field(pts, **kw):
    x, y, z = pts.T
    args = dict(v=V, x0=0.0, y0=0.0, sigma=5.0, q=-1.0, t_center=100.0)
    args.update(kw)
    return make_incident_field(x, y, z, erf=erf, **args)


def test_far_field_is_the_relativistic_point_charge():
    pts = np.array([[60.0, 10.0, 5.0], [0.0, 80.0, -30.0]])
    E = np.array(_field(pts)(100.0))            # electron at the origin
    dx, dy, dz = pts.T
    R3 = (dx**2 + dy**2 + (G*dz)**2)**1.5
    ref = np.array([-G*dx/R3, -G*dy/R3, -G*dz/R3])
    np.testing.assert_allclose(E, ref, rtol=1e-12)


def test_enclosed_charge_profile_at_one_sigma():
    # transverse point at r = sigma: E = q f(1)/sigma^2 * gamma,
    # f(1) = erf(1) - 2/sqrt(pi) e^-1 = 0.4276
    pts = np.array([[5.0, 0.0, 0.0]])
    Ex = _field(pts)(100.0)[0][0]
    f1 = erf(1.0) - 2/np.sqrt(np.pi)*np.exp(-1.0)
    np.testing.assert_allclose(Ex, -G*f1/25.0, rtol=1e-12)


def test_field_is_finite_at_the_charge_centre():
    pts = np.array([[0.0, 0.0, 0.0], [1e-6, 0.0, 0.0]])
    E = np.array(_field(pts)(100.0))
    assert np.all(np.isfinite(E))
    assert np.abs(E).max() < 1e-6


def test_plummer_profile_still_available():
    pts = np.array([[5.0, 0.0, 0.0]])
    Ex = _field(pts, profile="plummer")(100.0)[0][0]
    np.testing.assert_allclose(Ex, -G*5.0/(50.0**1.5), rtol=1e-12)


def test_ramp_is_smooth_and_complete():
    T = 10.0
    assert ramp_factor(0.0, T) == 0.0
    assert ramp_factor(T, T) == 1.0 and ramp_factor(3*T, T) == 1.0
    assert ramp_factor(5.0, 0.0) == 1.0           # 0 disables the ramp
    h = 1e-4
    for s in (0.0, T):                           # zero slope at both ends
        d = (ramp_factor(s + h, T) - ramp_factor(s - h, T))/(2*h)
        assert abs(d) < 1e-6
    ts = np.linspace(0, T, 101)
    assert np.all(np.diff([ramp_factor(t, T) for t in ts]) >= 0)


def test_ramp_scales_the_field():
    pts = np.array([[30.0, 0.0, 0.0]])
    full = _field(pts)(5.0)[0][0]
    half = _field(pts, ramp_len=10.0)(5.0)[0][0]
    np.testing.assert_allclose(half, 0.5*full, rtol=1e-12)
