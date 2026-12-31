"""
Tests for 2:1-Graded Multirate Adams-Bashforth Local Time Stepping (LTS-AB3)
on graded straight + curved Tet10 + Drude ADE + 3D CFS-UPML meshes (lts.py).
"""
import numpy as np
from scipy.special import erf

from dgtd import (
    LTSDGTDWorkspace,
    assign_lts_tiers,
    build_curved_operators,
    build_reference_full,
    detect_curved_tets,
    geometric_factors,
    normals_surface,
    orient_tets,
    reorder_elements_lts,
)
from dgtd.curved import TET10_EDGES, build_nodes_tet10
from dgtd.dg_connect import build_face_connectivity
from dgtd.kernels import FastDGTDWorkspace, reorder_elements
from dgtd.pml import CFSUPML, build_pml_profiles
from dgtd.solver import RK4A, RK4B, RK4C


def _graded_tet10_mesh():
    """
    Non-uniformly graded 3D mesh (fine near origin, 4x coarser near outer boundary)
    producing multiple LTS tiers with curved central metal elements and outer PML.
    """
    g = np.array([-80.0, -35.0, -10.0, 10.0, 35.0, 80.0])
    X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
    VX4 = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    n = len(g) - 1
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

    # Promote to Tet10 with curved mid-edge nodes inside the central metal box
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
                if np.max(np.abs(mid)) <= 10.0 + 1e-6:
                    mid = mid + np.array([0.4, -0.3, 0.25])
                edge_map[key] = len(pts)
                pts.append(mid)
            EToV10[k, loc] = edge_map[key]
    return np.array(pts, dtype=float), EToV10


def _insphere(VX, EToV):
    vt = VX[EToV]
    v0, v1, v2, v3 = vt[:, 0], vt[:, 1], vt[:, 2], vt[:, 3]
    vol = np.abs(np.einsum('ij,ij->i', np.cross(v1 - v0, v2 - v0), v3 - v0)) / 6.0
    ta = lambda a, b, c: 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return 3.0 * vol / (ta(v0, v1, v2) + ta(v0, v1, v3) + ta(v1, v2, v3) + ta(v0, v2, v3))


def test_lts_tier_grading_invariant_and_multirate_accuracy_vs_rk4():
    """
    Multirate AB3-LTS (with >= 2 tiers, curved Tet10, Drude ADE + oblique
    electron source, and 3D CFS-UPML) must:
      1. Satisfy the strict 2:1 face-neighbor tier invariant |l_k - l_{k'}| <= 1,
      2. Reduce element evaluations per macro-step (work_frac < 1.0),
      3. Match global RK4(5) accurately and show clean O(dt^3) temporal
         convergence as dt0 is halved!
    """
    VX, EToV10_raw = _graded_tet10_mesh()
    ref = build_reference_full(2)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt, LIFT = ref['Dr'], ref['Ds'], ref['Dt'], ref['LIFT']

    x0, y0, z0 = build_nodes_tet10(VX, EToV10_raw, ref)
    _, _, _, pml_raw = build_pml_profiles(x0, y0, z0, 80.0, 80.0, 80.0, 40.0)
    cen = VX[EToV10_raw[:, :4]].mean(axis=1)
    metal_raw = (~pml_raw) & (np.max(np.abs(cen), axis=1) < 11.0)
    _, _, EToE_raw, _ = build_face_connectivity(EToV10_raw[:, :4], x0, y0, z0, ref['fmask'], Nfp)
    r_in_raw = _insphere(VX, EToV10_raw[:, :4])

    tiers_raw, work_frac = assign_lts_tiers(r_in_raw, EToE_raw, max_tiers=3)
    assert tiers_raw.max() >= 1, "graded mesh must produce >= 2 LTS tiers"
    assert work_frac < 1.0, f"expected multirate work reduction, got {work_frac:.3f}"
    # Verify strict 2:1 face grading invariant across every single face
    assert np.max(np.abs(tiers_raw[:, None] - tiers_raw[EToE_raw])) <= 1

    # --- Build LTS workspace ---
    perm_lts, EToV10_l, metal_l, pml_l, tiers_l, t_starts, t_ends = reorder_elements_lts(
        EToV10_raw, metal_raw, pml_raw, tiers_raw
    )
    EToV_l = EToV10_l[:, :4]
    K = len(EToV_l)
    is_c_l, _ = detect_curved_tets(VX, EToV10_l)
    assert is_c_l.any()
    xl, yl, zl = build_nodes_tet10(VX, EToV10_l, ref)
    rx, ry, rz, sx, sy, sz, tx, ty, tz, _ = geometric_factors(xl, yl, zl, Dr, Ds, Dt)
    nx, ny, nz, _, Fs, _ = normals_surface(xl, yl, zl, Dr, Ds, Dt, ref['fmask'], Nfp)
    vM, vP, EToE_l, _ = build_face_connectivity(EToV_l, xl, yl, zl, ref['fmask'], Nfp)
    mapB = (vM == vP)
    c_ops_l = build_curved_operators(VX, EToV10_l, np.where(is_c_l)[0], ref)
    sig_x, sig_y, sig_z, _ = build_pml_profiles(xl, yl, zl, 80.0, 80.0, 80.0, 40.0)
    pml_coeffs_l = CFSUPML(sig_x, sig_y, sig_z, pml_l, alpha=5e-4, xp=np).coeffs
    op_l = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
                rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
                nx=nx, ny=ny, nz=nz, Fscale=Fs,
                vmapM=vM, vmapP=vP, mapB=mapB, K=K, Np=Np, Nfp=Nfp)
    src_l = dict(xm=xl[metal_l], ym=yl[metal_l], zm=zl[metal_l],
                 v=0.4, x0=0.0, y0=18.0, sigma=5.0, q=-1.0,
                 t_center=10.0, ramp_len=6.0, profile="gaussian",
                 theta_deg=25.0, erf=erf)

    # --- Build global RK4 reference on the same mesh (reordered for FastDGTDWorkspace) ---
    perm_rk, EToV10_r, metal_r, pml_r, K_m, K_p = reorder_elements(EToV10_raw, metal_raw, pml_raw)
    EToV_r = EToV10_r[:, :4]
    is_c_r, _ = detect_curved_tets(VX, EToV10_r)
    xr, yr, zr = build_nodes_tet10(VX, EToV10_r, ref)
    rxr, ryr, rzr, sxr, syr, szr, txr, tyr, tzr, _ = geometric_factors(xr, yr, zr, Dr, Ds, Dt)
    nxr, nyr, nzr, _, Fsr, _ = normals_surface(xr, yr, zr, Dr, Ds, Dt, ref['fmask'], Nfp)
    vMr, vPr, _, _ = build_face_connectivity(EToV_r, xr, yr, zr, ref['fmask'], Nfp)
    c_ops_r = build_curved_operators(VX, EToV10_r, np.where(is_c_r)[0], ref)
    sx_r, sy_r, sz_r, _ = build_pml_profiles(xr, yr, zr, 80.0, 80.0, 80.0, 40.0)
    pml_coeffs_r = CFSUPML(sx_r, sy_r, sz_r, pml_r, alpha=5e-4, xp=np).coeffs
    op_r = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
                rx=rxr, ry=ryr, rz=rzr, sx=sxr, sy=syr, sz=szr, tx=txr, ty=tyr, tz=tzr,
                nx=nxr, ny=nyr, nz=nzr, Fscale=Fsr,
                vmapM=vMr, vmapP=vPr, mapB=(vMr == vPr), K=K, Np=Np, Nfp=Nfp)
    ws_rk = FastDGTDWorkspace(
        op_r, K_metal=K_m, K_phys=K_p, wp2=0.01, gamma=0.02,
        bc="silver-muller", absorber="pml", pml_coeffs=pml_coeffs_r, pml_alpha=5e-4,
        src_params=dict(xm=xr[:K_m], ym=yr[:K_m], zm=zr[:K_m],
                        v=0.4, x0=0.0, y0=18.0, sigma=5.0, q=-1.0,
                        t_center=10.0, ramp_len=6.0, profile="gaussian",
                        theta_deg=25.0, erf=erf),
        curved_ops=c_ops_r, xp=np, dtype=np.float64,
    )

    T_final = 4.0
    # Fine RK4 reference
    n_rk = 80
    dt_rk = T_final / n_rk
    for step in range(n_rk):
        for i in range(5):
            ws_rk.compute_rhs((step + RK4C[i]) * dt_rk)
            ws_rk.rk4_stage_update(RK4A[i], RK4B[i], dt_rk)
    # Map RK4 U (6, K, Np) -> raw element ordering -> LTS element ordering (K, 6, Np)
    inv_rk = np.argsort(perm_rk)
    U_ref_lts = ws_rk.U[:, inv_rk[perm_lts], :].transpose(1, 0, 2)

    # Run LTS-AB3 at two step sizes (dt0 and dt0/2) to verify accuracy & convergence!
    errs = []
    for n_macro in (16, 32):
        ws_lts = LTSDGTDWorkspace(
            op_l, tiers=tiers_l, tier_starts=t_starts, tier_ends=t_ends, EToE=EToE_l,
            metal_mask=metal_l, pml_mask=pml_l, wp2=0.01, gamma=0.02,
            bc="silver-muller", absorber="pml", pml_coeffs=pml_coeffs_l, pml_alpha=5e-4,
            src_params=src_l, curved_ops=c_ops_l, xp=np, dtype=np.float64,
        )
        dt_macro = T_final / n_macro
        dt0 = dt_macro / ws_lts.substeps_per_macro
        t_cur = 0.0
        for _ in range(n_macro):
            t_cur = ws_lts.step_macro(t_cur, dt0)
        assert abs(t_cur - T_final) < 1e-12
        rel_err = np.linalg.norm(ws_lts.U - U_ref_lts) / np.linalg.norm(U_ref_lts)
        errs.append(rel_err)

    # Must match RK4 tightly and decrease sharply (~4-8x) when dt is halved!
    assert errs[1] < 1e-3, f"LTS-AB3 error too high: {errs}"
    assert errs[0] / errs[1] > 3.5, f"LTS-AB3 did not converge at >= 2nd-3rd order: {errs}"
