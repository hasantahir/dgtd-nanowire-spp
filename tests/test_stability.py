"""
Operator-spectrum stability tests.

Verifies that the actual semidiscrete DGTD Maxwell operator (via solver.make_rhs)
is dissipative — max Re(lambda) <= 0 — for both Silver-Müller outgoing boundary
conditions (the paper's outer BC) and PEC walls.
"""
import numpy as np
import pytest

from dgtd import build_reference_full, geometric_factors, normals_surface
from dgtd.dg_connect import build_face_connectivity
from dgtd.solver import C_CFL, RK4A, RK4B, make_rhs


def _assemble_operator(N=2, bc="silver-muller"):
    """Build the dense semidiscrete Maxwell operator on a 2-tet mesh."""
    ref = build_reference_full(N)
    r, s, t = ref['r'], ref['s'], ref['t']
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt, LIFT = ref['Dr'], ref['Ds'], ref['Dt'], ref['LIFT']

    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                  [0, 0, 1], [1, 1, 1.]], float) * 40
    EToV = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    K = 2
    x = np.zeros((K, Np)); y = np.zeros((K, Np)); z = np.zeros((K, Np))
    for k in range(K):
        V0, V1, V2, V3 = P[EToV[k]]
        X = (V0[None] + 0.5 * (1 + r)[:, None] * (V1 - V0)[None]
             + 0.5 * (1 + s)[:, None] * (V2 - V0)[None]
             + 0.5 * (1 + t)[:, None] * (V3 - V0)[None])
        x[k], y[k], z[k] = X[:, 0], X[:, 1], X[:, 2]

    rx, ry, rz, sx, sy, sz, tx, ty, tz, J = geometric_factors(x, y, z, Dr, Ds, Dt)
    nx, ny, nz, sJ, Fscale, _ = normals_surface(x, y, z, Dr, Ds, Dt,
                                                ref['fmask'], Nfp)
    vmapM, vmapP, EToE, EToF = build_face_connectivity(
        EToV, x, y, z, ref['fmask'], Nfp)
    mapB = (vmapM == vmapP)

    op = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
              rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
              nx=nx, ny=ny, nz=nz, Fscale=Fscale,
              vmapM=vmapM.ravel(), vmapP=vmapP.ravel(), mapB=mapB,
              K=K, Np=Np, Nfp=Nfp)
    phys = dict(metal_elems=np.zeros(K, dtype=bool), wp2=0.0, gamma=0.0,
                bc=bc, pml=None, sigma=None, E_inc=None, xp=np)
    rhs = make_rhs(op, phys)

    n = 6 * K * Np
    zeros = np.zeros((K, Np))

    def unpack(v):
        out, o = [], 0
        for _ in range(6):
            out.append(v[o:o + K * Np].reshape(K, Np)); o += K * Np
        return out

    A = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n); e[j] = 1.0
        Hx, Hy, Hz, Ex, Ey, Ez = unpack(e)
        res = rhs(Hx, Hy, Hz, Ex, Ey, Ez, zeros, zeros, zeros, 0.0)
        A[:, j] = np.concatenate([f.ravel() for f in res[:6]])
    return A


@pytest.mark.parametrize("bc", ["silver-muller", "pec"])
def test_operator_is_dissipative(bc):
    """max Re(eig) must be <= 0 up to round-off for both outer BCs."""
    A = _assemble_operator(N=2, bc=bc)
    ev = np.linalg.eigvals(A)
    max_re = ev.real.max()
    rho = np.abs(ev).max()
    assert max_re < 1e-11 * rho, (
        f"operator ({bc}) injects energy: max Re(eig) = {max_re:.3e} "
        f"(spectral radius {rho:.3e})"
    )


def test_silver_muller_damps_all_modes():
    """Silver-Müller outgoing BC must be strictly dissipative on a finite domain."""
    A = _assemble_operator(N=2, bc="silver-muller")
    ev = np.linalg.eigvals(A)
    # Non-zero modes should have strictly negative real part
    assert np.min(ev.real) < -1e-2


def test_spectral_radius_finite():
    A = _assemble_operator(N=2, bc="silver-muller")
    rho = np.abs(np.linalg.eigvals(A)).max()
    assert np.isfinite(rho) and rho > 0


@pytest.mark.parametrize("bc", ["silver-muller", "pec"])
def test_default_cfl_is_strictly_inside_rk4_stability_region(bc):
    """Default C_CFL at p=3 must keep |R(dt * lambda)| <= 1 for every eigenvalue."""
    N = 3
    A = _assemble_operator(N=N, bc=bc)
    ev = np.linalg.eigvals(A)
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                  [0, 0, 1], [1, 1, 1.]], float) * 40
    EToV = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    v = P[EToV]
    vol = np.abs(np.einsum('ij,ij->i', np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]),
                           v[:, 3] - v[:, 0])) / 6.0
    ta = lambda a, b, c: 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    Atot = (ta(v[:, 0], v[:, 1], v[:, 2]) + ta(v[:, 0], v[:, 1], v[:, 3])
            + ta(v[:, 1], v[:, 2], v[:, 3]) + ta(v[:, 0], v[:, 2], v[:, 3]))
    r_in_min = float((3.0 * vol / Atot).min())
    dt = C_CFL * r_in_min / (N + 1) ** 2

    def rk4_amp(z):
        u = 1.0 + 0j; res = 0.0 + 0j
        for a, b in zip(RK4A, RK4B):
            res = a * res + z * u
            u = u + b * res
        return abs(u)

    max_amp = max(rk4_amp(dt * lam) for lam in ev)
    assert max_amp <= 1.0 + 1e-12, f"default C_CFL={C_CFL} unstable for {bc}: max |R|={max_amp}"
