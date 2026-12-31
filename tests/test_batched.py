"""
Equivalence tests for Batched Multi-Trajectory GPU-DGTD (batched.py)
against independent FastDGTDWorkspace runs on straight + curved Tet10 +
Drude ADE + oblique sources + 3D CFS-UPML meshes.
"""
import numpy as np
import pytest
from scipy.special import erf

from dgtd import (
    BatchedDGTDWorkspace,
    build_curved_operators,
    build_reference_full,
    detect_curved_tets,
    geometric_factors,
    normals_surface,
    orient_tets,
)
from dgtd.curved import TET10_EDGES, build_nodes_tet10
from dgtd.dg_connect import build_face_connectivity
from dgtd.kernels import FastDGTDWorkspace, reorder_elements
from dgtd.pml import CFSUPML, build_pml_profiles
from dgtd.solver import RK4A, RK4B, RK4C, build_nodes_highorder


def _cube_mesh_tet10(n=3, size=120.0, bulge=0.6):
    g = np.linspace(-size / 2, size / 2, n + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
    VX4 = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    idx = lambda i, j, k: (i * (n + 1) + j) * (n + 1) + k
    paths = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    tets = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for p in paths:
                    c = [i, j, k]; vs = [idx(*c)]
                    for ax in p:
                        c[ax] += 1; vs.append(idx(*c))
                    tets.append(vs)
    EToV4, _ = orient_tets(VX4, np.array(tets, dtype=np.int64))

    # Promote to Tet10 and slightly bulge edges inside the central metal region
    pts = list(VX4)
    edge_map = {}
    EToV10 = np.zeros((len(EToV4), 10), dtype=np.int64)
    EToV10[:, :4] = EToV4
    for k in range(len(EToV4)):
        for loc, (a, b) in enumerate(TET10_EDGES, start=4):
            va, vb = int(EToV4[k, a]), int(EToV4[k, b])
            key = (min(va, vb), max(va, vb))
            if key not in edge_map:
                mid = 0.5 * (VX4[va] + VX4[vb])
                if np.linalg.norm(mid) < 25.0:
                    mid = mid + np.array([bulge, 0.5 * bulge, -0.3 * bulge])
                edge_map[key] = len(pts)
                pts.append(mid)
            EToV10[k, loc] = edge_map[key]
    return np.array(pts, dtype=float), EToV10


@pytest.mark.parametrize("dtype,rtol,atol", [
    (np.float64, 1e-11, 1e-13),
    (np.float32, 1e-4, 1e-6),
])
def test_batched_workspace_matches_independent_runs_curved_pml_oblique(dtype, rtol, atol):
    """
    BatchedDGTDWorkspace evolving B=3 heterogeneous trajectories (different x0
    AND oblique angles theta_deg = 0, 30, -45) on a curved Tet10 + Drude +
    CFS-UPML mesh must match 3 independent FastDGTDWorkspace runs exactly.
    """
    VX, EToV10 = _cube_mesh_tet10(n=3, size=120.0, bulge=0.6)
    ref = build_reference_full(2)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt, LIFT = ref['Dr'], ref['Ds'], ref['Dt'], ref['LIFT']

    x_t, y_t, z_t = build_nodes_tet10(VX, EToV10, ref)
    _, _, _, pml_el = build_pml_profiles(x_t, y_t, z_t, 60.0, 60.0, 60.0, 30.0)
    cen = VX[EToV10[:, :4]].mean(axis=1)
    metal = (~pml_el) & (np.max(np.abs(cen), axis=1) < 20.0)
    _, EToV10, metal, pml_el, K_m, K_p = reorder_elements(EToV10, metal, pml_el)
    EToV = EToV10[:, :4]
    K = len(EToV)

    is_c, _ = detect_curved_tets(VX, EToV10)
    assert is_c.any()
    x, y, z = build_nodes_tet10(VX, EToV10, ref)
    rx, ry, rz, sx, sy, sz, tx, ty, tz, _ = geometric_factors(x, y, z, Dr, Ds, Dt)
    nx, ny, nz, _, Fs, _ = normals_surface(x, y, z, Dr, Ds, Dt, ref['fmask'], Nfp)
    vM, vP, _, _ = build_face_connectivity(EToV, x, y, z, ref['fmask'], Nfp)
    mapB = (vM == vP)
    c_ops = build_curved_operators(VX, EToV10, np.where(is_c)[0], ref)

    sig_x, sig_y, sig_z, _ = build_pml_profiles(x, y, z, 60.0, 60.0, 60.0, 30.0)
    pml_coeffs = CFSUPML(sig_x, sig_y, sig_z, pml_el, alpha=5e-4, xp=np, dtype=dtype).coeffs
    op = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
              rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
              nx=nx, ny=ny, nz=nz, Fscale=Fs,
              vmapM=vM, vmapP=vP, mapB=mapB, K=K, Np=Np, Nfp=Nfp)

    trajs = [
        dict(x0=-10.0, y0=25.0, theta_deg=0.0,   v=0.4, sigma=5.0, q=-1.0, t_center=20.0, ramp_len=10.0, profile="gaussian", erf=erf),
        dict(x0=0.0,   y0=25.0, theta_deg=30.0,  v=0.4, sigma=5.0, q=-1.0, t_center=20.0, ramp_len=10.0, profile="gaussian", erf=erf),
        dict(x0=12.0,  y0=22.0, theta_deg=-45.0, v=0.4, sigma=5.0, q=-1.0, t_center=20.0, ramp_len=10.0, profile="gaussian", erf=erf),
    ]

    ws_batched = BatchedDGTDWorkspace(
        op, B=len(trajs), K_metal=K_m, K_phys=K_p, wp2=0.01, gamma=0.02,
        bc="silver-muller", absorber="pml", pml_coeffs=pml_coeffs, pml_alpha=5e-4,
        metal_coords=(x[:K_m], y[:K_m], z[:K_m]), src_list=trajs,
        curved_ops=c_ops, xp=np, dtype=dtype,
    )

    ws_singles = [
        FastDGTDWorkspace(
            op, K_metal=K_m, K_phys=K_p, wp2=0.01, gamma=0.02,
            bc="silver-muller", absorber="pml", pml_coeffs=pml_coeffs, pml_alpha=5e-4,
            src_params=dict(xm=x[:K_m], ym=y[:K_m], zm=z[:K_m], **tr),
            curved_ops=c_ops, xp=np, dtype=dtype,
        )
        for tr in trajs
    ]

    dt = 0.4
    for step in range(5):
        for i in range(5):
            t_st = (step + RK4C[i]) * dt
            ws_batched.compute_rhs(t_st)
            ws_batched.rk4_stage_update(RK4A[i], RK4B[i], dt)
            for ws in ws_singles:
                ws.compute_rhs(t_st)
                ws.rk4_stage_update(RK4A[i], RK4B[i], dt)

    for b, ws in enumerate(ws_singles):
        np.testing.assert_allclose(ws_batched.U[b], ws.U, rtol=rtol, atol=atol)
        np.testing.assert_allclose(ws_batched.J[b], ws.J, rtol=rtol, atol=atol)
        np.testing.assert_allclose(ws_batched.P[b], ws.P, rtol=rtol, atol=atol)
