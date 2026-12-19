"""
Tests for Warburton (2006) Warp-and-Blend nodes and order-2 isoparametric
curved Tet10 DGTD elements (dg_nodal3d.py, curved.py, kernels.py, sampling.py).
"""
import numpy as np
import pytest

from dgtd import (
    build_curved_operators,
    build_reference_full,
    detect_curved_tets,
    geometric_factors,
    normals_surface,
    orient_tet10,
    warp_blend_nodes3d,
)
from dgtd.curved import TET10_EDGES, build_nodes_tet10, tet10_basis_grad
from dgtd.dg_connect import build_face_connectivity
from dgtd.dg_nodal3d import equinodes3d, lgl_nodes, vandermonde3d
from dgtd.kernels import FastDGTDWorkspace
from dgtd.sampling import PointSampler


def _two_tet_curved_mesh(bulge_amp=1.2):
    """Two Tet10s sharing a curved interior face (face 2 of tet 0 == face 0 of tet 1)."""
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                  [0, 0, 1], [1, 1, 1.]], float) * 10.0
    EToV4 = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int64)
    bulge = {
        (1, 2): np.array([bulge_amp, bulge_amp, 0.0]),
        (1, 3): np.array([bulge_amp, 0.0, bulge_amp]),
        (2, 3): np.array([0.0, bulge_amp, bulge_amp]),
    }
    pts = list(P)
    edge_node = {}
    EToV10 = np.zeros((2, 10), dtype=np.int64)
    EToV10[:, :4] = EToV4
    for k in range(2):
        for loc, (a, b) in enumerate(TET10_EDGES, start=4):
            va, vb = int(EToV4[k, a]), int(EToV4[k, b])
            key = (min(va, vb), max(va, vb))
            if key not in edge_node:
                mid = 0.5 * (P[va] + P[vb]) + bulge.get(key, 0.0)
                edge_node[key] = len(pts)
                pts.append(mid)
            EToV10[k, loc] = edge_node[key]
    return np.array(pts, dtype=float), EToV10


def test_warp_blend_nodes_lebesgue_and_lgl_edges():
    """Warp-and-Blend nodes hit exact 1D LGL points on edges and beat equispaced."""
    rt, st, tt = equinodes3d(12)
    for N in (3, 4, 5):
        re, se, te = equinodes3d(N)
        rw, sw, tw = warp_blend_nodes3d(N)
        Ve = vandermonde3d(N, re, se, te)
        Vw = vandermonde3d(N, rw, sw, tw)
        Vt = vandermonde3d(N, rt, st, tt)
        le = np.max(np.sum(np.abs(Vt @ np.linalg.inv(Ve)), axis=1))
        lw = np.max(np.sum(np.abs(Vt @ np.linalg.inv(Vw)), axis=1))
        assert lw < le, f"N={N}: warp-blend Lebesgue {lw} >= equispaced {le}"

        on_e01 = (np.abs(sw + 1.0) < 1e-10) & (np.abs(tw + 1.0) < 1e-10)
        np.testing.assert_allclose(np.sort(rw[on_e01]), lgl_nodes(N), atol=1e-13)


def test_orient_tet10_preserves_curved_edges():
    VX, EToV10 = _two_tet_curved_mesh(bulge_amp=1.0)
    # Invert tet 0 by swapping vertices 2 and 3 (and edges 5<->9, 6<->7)
    bad = EToV10.copy()
    bad[0, 2], bad[0, 3] = EToV10[0, 3], EToV10[0, 2]
    bad[0, 5], bad[0, 9] = EToV10[0, 9], EToV10[0, 5]
    bad[0, 6], bad[0, 7] = EToV10[0, 7], EToV10[0, 6]
    fixed, nflip = orient_tet10(VX, bad)
    assert nflip == 1
    np.testing.assert_array_equal(fixed, EToV10)


def test_curved_ops_reduce_exactly_to_affine_when_straight():
    """On straight Tet10s (zero bulge), curved workspace == affine workspace to <1e-12."""
    VX, EToV10 = _two_tet_curved_mesh(bulge_amp=0.0)
    is_c, _ = detect_curved_tets(VX, EToV10)
    assert not is_c.any()

    ref = build_reference_full(3)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt, LIFT = ref['Dr'], ref['Ds'], ref['Dt'], ref['LIFT']
    x, y, z = build_nodes_tet10(VX, EToV10, ref)
    rx, ry, rz, sx, sy, sz, tx, ty, tz, _ = geometric_factors(x, y, z, Dr, Ds, Dt)
    nx, ny, nz, _, Fs, _ = normals_surface(x, y, z, Dr, Ds, Dt, ref['fmask'], Nfp)
    vM, vP, _, _ = build_face_connectivity(EToV10[:, :4], x, y, z, ref['fmask'], Nfp)
    mapB = (vM == vP)
    op = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
              rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
              nx=nx, ny=ny, nz=nz, Fscale=Fs, vmapM=vM, vmapP=vP, mapB=mapB,
              K=2, Np=Np, Nfp=Nfp)

    c_ops = build_curved_operators(VX, EToV10, np.array([0, 1]), ref)
    ws_aff = FastDGTDWorkspace(op, K_metal=0, K_phys=2, wp2=0.0, gamma=0.0,
                               bc="silver-muller", absorber="sponge", xp=np)
    ws_crv = FastDGTDWorkspace(op, K_metal=0, K_phys=2, wp2=0.0, gamma=0.0,
                               bc="silver-muller", absorber="sponge",
                               curved_ops=c_ops, xp=np)

    rng = np.random.default_rng(7)
    U0 = rng.standard_normal(ws_aff.U.shape)
    ws_aff.U[:] = U0; ws_crv.U[:] = U0
    ws_aff.compute_rhs(0.0); ws_crv.compute_rhs(0.0)
    np.testing.assert_allclose(ws_crv.dU, ws_aff.dU, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("bc", ["silver-muller", "pec"])
def test_curved_two_tet_workspace_eigenvalues_strictly_stable(bc):
    """
    Full semidiscrete Maxwell operator of FastDGTDWorkspace on two strongly
    curved Tet10s sharing a curved interior face must satisfy max Re(eig) <= 0.
    """
    VX, EToV10 = _two_tet_curved_mesh(bulge_amp=1.2)
    is_c, _ = detect_curved_tets(VX, EToV10)
    assert is_c.all()

    N = 2
    ref = build_reference_full(N)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt, LIFT = ref['Dr'], ref['Ds'], ref['Dt'], ref['LIFT']
    x, y, z = build_nodes_tet10(VX, EToV10, ref)
    rx, ry, rz, sx, sy, sz, tx, ty, tz, _ = geometric_factors(x, y, z, Dr, Ds, Dt)
    nx, ny, nz, _, Fs, _ = normals_surface(x, y, z, Dr, Ds, Dt, ref['fmask'], Nfp)
    vM, vP, _, _ = build_face_connectivity(EToV10[:, :4], x, y, z, ref['fmask'], Nfp)
    mapB = (vM == vP)
    op = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
              rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
              nx=nx, ny=ny, nz=nz, Fscale=Fs, vmapM=vM, vmapP=vP, mapB=mapB,
              K=2, Np=Np, Nfp=Nfp)

    c_ops = build_curved_operators(VX, EToV10, np.array([0, 1]), ref)
    ws = FastDGTDWorkspace(op, K_metal=0, K_phys=2, wp2=0.0, gamma=0.0,
                           bc=bc, absorber="sponge", curved_ops=c_ops, xp=np)

    n = 6 * 2 * Np
    A = np.zeros((n, n))
    for j in range(n):
        ws.U.fill(0.0)
        ws.U.ravel()[j] = 1.0
        ws.compute_rhs(0.0)
        A[:, j] = ws.dU.ravel()

    ev = np.linalg.eigvals(A)
    max_re = ev.real.max()
    rho = np.abs(ev).max()
    assert max_re < 1e-11 * rho, f"curved {bc} unstable: max_re={max_re:.3e}, rho={rho:.3e}"


def test_curved_point_sampler_exact_inside_bulged_tet10():
    """
    PointSampler with EToV10 must locate points inside the curved quadratic
    bulge (even outside the straight 4-vertex hull!) and reproduce degree<=N
    polynomials in reference coordinates to machine precision.
    """
    VX, EToV10 = _two_tet_curved_mesh(bulge_amp=1.2)
    is_c, _ = detect_curved_tets(VX, EToV10)
    N = 3
    ref = build_reference_full(N)
    x, y, z = build_nodes_tet10(VX, EToV10, ref)

    # Pick interior reference points in tet 0 near its bulged face 2 (r+s+t ~ -1.05),
    # which lie OUTSIDE the straight vertex hull of tet 0!
    r_test = np.array([-0.2, 0.0, -0.35, -0.1])
    s_test = np.array([-0.2, -0.35, 0.0, -0.5])
    t_test = np.array([-0.65, -0.7, -0.7, -0.45])
    phi, _ = tet10_basis_grad(r_test, s_test, t_test)
    pts = phi @ VX[EToV10[0]]

    # Test polynomial in reference coordinates (mapped onto tet 0 & 1 via nodal field)
    f_ref = lambda r, s, t: 0.4 + 0.3 * r - 0.5 * s * t + 0.2 * (r ** 2) * s
    u = np.tile(f_ref(ref['r'], ref['s'], ref['t'])[None, :], (2, 1))

    sampler = PointSampler(VX, EToV10[:, :4], ref, N, pts,
                           EToV10=EToV10, is_curved=is_c)
    assert sampler.n_missing == 0
    np.testing.assert_allclose(sampler(u), f_ref(r_test, s_test, t_test), atol=1e-11)


def test_transposed_curved_raw_kernel_layout_matches_workspace():
    """
    Verify line-for-line that the transposed (Np, Np, K_c) matrix layout and
    fused volume-curl + Minv-lift arithmetic used by dgtd_curved_vol_lift on
    GPU reproduces FastDGTDWorkspace.dU to machine precision (<1e-13).
    """
    VX, EToV10 = _two_tet_curved_mesh(bulge_amp=1.2)
    N = 3
    ref = build_reference_full(N)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt, LIFT = ref['Dr'], ref['Ds'], ref['Dt'], ref['LIFT']
    x, y, z = build_nodes_tet10(VX, EToV10, ref)
    rx, ry, rz, sx, sy, sz, tx, ty, tz, _ = geometric_factors(x, y, z, Dr, Ds, Dt)
    nx, ny, nz, _, Fs, _ = normals_surface(x, y, z, Dr, Ds, Dt, ref['fmask'], Nfp)
    vM, vP, _, _ = build_face_connectivity(EToV10[:, :4], x, y, z, ref['fmask'], Nfp)
    mapB = (vM == vP)
    op = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
              rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
              nx=nx, ny=ny, nz=nz, Fscale=Fs, vmapM=vM, vmapP=vP, mapB=mapB,
              K=2, Np=Np, Nfp=Nfp)

    c_ops = build_curved_operators(VX, EToV10, np.array([0, 1]), ref)
    ws = FastDGTDWorkspace(op, K_metal=0, K_phys=2, wp2=0.0, gamma=0.0,
                           bc="silver-muller", absorber="sponge",
                           curved_ops=c_ops, xp=np)
    assert ws.idx_dtype == np.int32
    assert ws.affine_geom

    rng = np.random.default_rng(123)
    ws.U[:] = rng.standard_normal(ws.U.shape)
    ws.compute_rhs(0.0)

    # Mirror the exact GPU RawKernel gather/transpose + vol_lift indexing
    idx = c_ops['curved_idx']
    K_c = len(idx)
    Dx_T = np.ascontiguousarray(c_ops['Dx'].transpose(1, 2, 0))
    Dy_T = np.ascontiguousarray(c_ops['Dy'].transpose(1, 2, 0))
    Dz_T = np.ascontiguousarray(c_ops['Dz'].transpose(1, 2, 0))
    Minv_T = np.ascontiguousarray(c_ops['Minv'].transpose(1, 2, 0))
    Uc_T = np.ascontiguousarray(ws.U[:, idx, :].transpose(0, 2, 1))       # (6, Np, K_c)
    Rc_T = np.ascontiguousarray(ws.curved['rlift_c'].transpose(0, 2, 1))  # (6, Np, K_c)

    dU_sim = np.zeros_like(ws.dU)
    for kc in range(K_c):
        e = int(idx[kc])
        for i in range(Np):
            a = np.zeros(6)
            for j in range(Np):
                dx, dy, dz, mi = Dx_T[i, j, kc], Dy_T[i, j, kc], Dz_T[i, j, kc], Minv_T[i, j, kc]
                Hx, Hy, Hz, Ex, Ey, Ez = Uc_T[:, j, kc]
                a[0] += (dy * Ez - dz * Ey) + mi * Rc_T[0, j, kc]
                a[1] += (dz * Ex - dx * Ez) + mi * Rc_T[1, j, kc]
                a[2] += (dx * Ey - dy * Ex) + mi * Rc_T[2, j, kc]
                a[3] += (dz * Hy - dy * Hz) + mi * Rc_T[3, j, kc]
                a[4] += (dx * Hz - dz * Hx) + mi * Rc_T[4, j, kc]
                a[5] += (dy * Hx - dx * Hy) + mi * Rc_T[5, j, kc]
            dU_sim[:, e, i] = a

    np.testing.assert_allclose(dU_sim, ws.dU, rtol=1e-13, atol=1e-13)

