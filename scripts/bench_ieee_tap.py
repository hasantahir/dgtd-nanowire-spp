"""
bench_ieee_tap.py — Live GPU Benchmark & Real-Data Validation Suite for the
Three IEEE TAP Algorithms:

  1. Algorithm 1 — Batched Multi-Trajectory GPU-DGTD (B = 1, 2, 4, 8)
  2. Algorithm 2 — Multirate AB3 Local Time Stepping (LTS) on Curved Tet10 +
                   Drude ADE + 3D CFS-UPML (1, 2, 3, 4 tiers)
  3. Algorithm 3 — Short-Time Matrix Pencil / SEM Complex-Pole Extraction
                   validated directly against real 200 fs DGTD scan data!

Usage on reznor (RTX A5000):
    python scripts/bench_ieee_tap.py paper_mesh.msh --fp32 --scan-dir scan_out
"""
import argparse
import json
import os
import time
import numpy as np

from dgtd import (
    BatchedDGTDWorkspace,
    LTSDGTDWorkspace,
    assign_lts_tiers,
    build_curved_operators,
    build_reference_full,
    detect_curved_tets,
    geometric_factors,
    normals_surface,
    orient_tet10,
    orient_tets,
    reorder_elements_lts,
    short_time_eels_mp,
)
from dgtd.analysis import C_NM_PER_FS, eels_from_trajectory, trim_recorded
from dgtd.curved import build_nodes_tet10
from dgtd.dg_connect import build_face_connectivity
from dgtd.kernels import FastDGTDWorkspace, reorder_elements
from dgtd.pml import CFSUPML, build_pml_profiles
from dgtd.solver import (
    C_CFL,
    GAMMA,
    L_WIRE,
    ORDER,
    PML_ALPHA,
    PML_NM,
    PML_SIGMA_MAX,
    Q_AMP,
    R_WIRE,
    RK4A,
    RK4B,
    RK4C,
    SIGMA_E,
    SRC_B,
    SRC_V,
    WP2,
    build_nodes_highorder,
    c_phys,
    read_tets,
)


def _insphere(VX, EToV):
    vt = VX[EToV]
    v0, v1, v2, v3 = vt[:, 0], vt[:, 1], vt[:, 2], vt[:, 3]
    vol = np.abs(np.einsum('ij,ij->i', np.cross(v1 - v0, v2 - v0), v3 - v0)) / 6.0
    ta = lambda a, b, c: 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return 3.0 * vol / (ta(v0, v1, v2) + ta(v0, v1, v3) + ta(v1, v2, v3) + ta(v0, v2, v3))


def benchmark_harmonic_on_real_scan(scan_dir, x0_nm=360.0):
    """Validate Algorithm 3 (Matrix Pencil SEM) on real 200 fs DGTD data."""
    p = os.path.join(scan_dir, f"x0_{x0_nm:06.1f}nm", "eels_line.npz")
    if not os.path.exists(p):
        print(f"[Alg 3] {p} not found; skipping real-data validation.")
        return
    print(f"\n=== Algorithm 3: Short-Time Matrix Pencil SEM vs 200 fs FFT ({p}) ===")
    d = np.load(p)
    t, Ez = trim_recorded(d['t'], d['Ez'])
    z = d['z']
    v = float(d['v'])
    t_c = float(d['t_center'])
    E_grid = np.linspace(0.05, 7.5, 800)

    g_200, _ = eels_from_trajectory(t, z, Ez, v, t_c, E_grid, taper_frac=0.12)
    tp_fs = (t - t_c) / C_NM_PER_FS

    for t_end in (40.0, 50.0, 60.0):
        m = tp_fs <= t_end
        g_fft, _ = eels_from_trajectory(t[m], z, Ez[m], v, t_c, E_grid, taper_frac=0.12)
        t0 = time.perf_counter()
        g_mp, _, mp = short_time_eels_mp(
            t[m], z, Ez[m], v, t_c, E_grid,
            t_fit_start_fs=8.0, n_svd=12, max_poles=40, sv_tol=2e-3,
        )
        el = time.perf_counter() - t0
        # Compare on fundamental SPP band [0.1, 5.0] eV and full [0.1, 7.0] eV
        b_n0 = (E_grid >= 0.1) & (E_grid <= 5.0)
        b_all = (E_grid >= 0.1) & (E_grid <= 7.0)
        e_fft_n0 = np.linalg.norm(g_fft[b_n0] - g_200[b_n0]) / np.linalg.norm(g_200[b_n0])
        e_mp_n0  = np.linalg.norm(g_mp[b_n0]  - g_200[b_n0]) / np.linalg.norm(g_200[b_n0])
        e_fft_all = np.linalg.norm(g_fft[b_all] - g_200[b_all]) / np.linalg.norm(g_200[b_all])
        e_mp_all  = np.linalg.norm(g_mp[b_all]  - g_200[b_all]) / np.linalg.norm(g_200[b_all])
        print(f"  T={t_end:4.0f} fs ({200/t_end:.1f}x shorter): "
              f"poles={len(mp['E_eV']):2d}, fit_err={mp['fit_rel_err']:.2e}, "
              f"n=0 relL2 FFT={e_fft_n0:.3f} vs MP={e_mp_n0:.3f} | "
              f"full relL2 FFT={e_fft_all:.3f} vs MP={e_mp_all:.3f} ({el:.2f} s)")
        if t_end == 50.0 and len(mp['E_eV']) > 0:
            print("    Top extracted QNM poles (E_eV, gamma_eV, Q):")
            for E_m, g_m, Q_m in list(zip(mp['E_eV'], mp['gamma_eV'], mp['Q']))[:8]:
                print(f"      E = {E_m:6.3f} eV, gamma = {g_m:6.4f} eV, Q = {Q_m:6.1f}")


def verify_gpu_kernels(cp, dtype):
    """Verify BatchedDGTDWorkspace & LTSDGTDWorkspace CUDA RawKernels vs NumPy CPU."""
    from scipy.special import erf as sp_erf
    from cupyx.scipy.special import erf as cp_erf
    from dgtd.curved import TET10_EDGES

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
    pts = list(VX4); emap = {}
    EToV10 = np.zeros((len(EToV4), 10), dtype=np.int64); EToV10[:, :4] = EToV4
    for k in range(len(EToV4)):
        for loc, (a, b) in enumerate(TET10_EDGES, start=4):
            va, vb = int(EToV4[k, a]), int(EToV4[k, b])
            key = (min(va, vb), max(va, vb))
            if key not in emap:
                mid = 0.5 * (VX4[va] + VX4[vb])
                if np.max(np.abs(mid)) <= 10.0 + 1e-6:
                    mid = mid + np.array([0.4, -0.3, 0.25])
                emap[key] = len(pts); pts.append(mid)
            EToV10[k, loc] = emap[key]
    VX = np.array(pts, dtype=float)
    ref = build_reference_full(2)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt, LIFT = ref['Dr'], ref['Ds'], ref['Dt'], ref['LIFT']
    x0, y0, z0 = build_nodes_tet10(VX, EToV10, ref)
    _, _, _, pml_raw = build_pml_profiles(x0, y0, z0, 80.0, 80.0, 80.0, 40.0)
    cen = VX[EToV10[:, :4]].mean(axis=1)
    metal_raw = (~pml_raw) & (np.max(np.abs(cen), axis=1) < 11.0)
    tol = 2e-4 if dtype == np.float32 else 1e-11

    # 1. Verify BatchedDGTDWorkspace GPU vs CPU (B=3, curved + Drude + oblique + PML)
    _, E_b, m_b, p_b, Km, Kp = reorder_elements(EToV10, metal_raw, pml_raw)
    K = len(E_b)
    is_c, _ = detect_curved_tets(VX, E_b)
    x, y, z = build_nodes_tet10(VX, E_b, ref)
    rx, ry, rz, sx, sy, sz, tx, ty, tz, _ = geometric_factors(x, y, z, Dr, Ds, Dt)
    nx, ny, nz, _, Fs, _ = normals_surface(x, y, z, Dr, Ds, Dt, ref['fmask'], Nfp)
    vM, vP, EToE_b, _ = build_face_connectivity(E_b[:, :4], x, y, z, ref['fmask'], Nfp)
    c_ops = build_curved_operators(VX, E_b, np.where(is_c)[0], ref)
    sxp, syp, szp, _ = build_pml_profiles(x, y, z, 80.0, 80.0, 80.0, 40.0)
    op = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
              rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
              nx=nx, ny=ny, nz=nz, Fscale=Fs, vmapM=vM, vmapP=vP, mapB=(vM == vP),
              K=K, Np=Np, Nfp=Nfp)
    trajs_cpu = [
        dict(x0=-5.0, y0=18.0, theta_deg=0.0, v=0.4, sigma=5.0, q=-1.0, t_center=10.0, ramp_len=5.0, profile="gaussian", erf=sp_erf),
        dict(x0=0.0,  y0=18.0, theta_deg=30.0, v=0.4, sigma=5.0, q=-1.0, t_center=10.0, ramp_len=5.0, profile="gaussian", erf=sp_erf),
        dict(x0=6.0,  y0=18.0, theta_deg=-40.0, v=0.4, sigma=5.0, q=-1.0, t_center=10.0, ramp_len=5.0, profile="gaussian", erf=sp_erf),
    ]
    trajs_gpu = [dict(t, erf=cp_erf) for t in trajs_cpu]
    ws_bc = BatchedDGTDWorkspace(
        op, B=3, K_metal=Km, K_phys=Kp, wp2=0.01, gamma=0.02, bc="silver-muller", absorber="pml",
        pml_coeffs=CFSUPML(sxp, syp, szp, p_b, alpha=5e-4, xp=np, dtype=dtype).coeffs,
        pml_alpha=5e-4, metal_coords=(x[:Km], y[:Km], z[:Km]), src_list=trajs_cpu,
        curved_ops=c_ops, xp=np, dtype=dtype)
    ws_bg = BatchedDGTDWorkspace(
        op, B=3, K_metal=Km, K_phys=Kp, wp2=0.01, gamma=0.02, bc="silver-muller", absorber="pml",
        pml_coeffs=CFSUPML(sxp, syp, szp, p_b, alpha=5e-4, xp=cp, dtype=dtype).coeffs,
        pml_alpha=5e-4, metal_coords=(x[:Km], y[:Km], z[:Km]), src_list=trajs_gpu,
        curved_ops=c_ops, xp=cp, dtype=dtype)
    for step in range(3):
        for i in range(5):
            ts = (step + RK4C[i]) * 0.25
            ws_bc.compute_rhs(ts); ws_bc.rk4_stage_update(RK4A[i], RK4B[i], 0.25)
            ws_bg.compute_rhs(ts); ws_bg.rk4_stage_update(RK4A[i], RK4B[i], 0.25)
    cp.cuda.Stream.null.synchronize()
    err_b = np.linalg.norm(cp.asnumpy(ws_bg.U) - ws_bc.U) / np.linalg.norm(ws_bc.U)
    print(f"[verify] BatchedDGTDWorkspace (B=3, curved+PML+oblique) GPU vs CPU rel_err = {err_b:.3e} -> {'PASS' if err_b < tol else 'FAIL'}", flush=True)
    if err_b >= tol:
        raise RuntimeError(f"Batched GPU/CPU mismatch: {err_b:.3e}")

    # 2. Verify LTSDGTDWorkspace GPU vs CPU (multirate curved + Drude + oblique + PML)
    r_in = _insphere(VX, E_b[:, :4])
    tiers_raw, _ = assign_lts_tiers(r_in, EToE_b, max_tiers=3)
    _, E_l, m_l, p_l, tiers_l, ts_l, te_l = reorder_elements_lts(E_b, m_b, p_b, tiers_raw)
    is_cl, _ = detect_curved_tets(VX, E_l)
    xl, yl, zl = build_nodes_tet10(VX, E_l, ref)
    rxl, ryl, rzl, sxl, syl, szl, txl, tyl, tzl, _ = geometric_factors(xl, yl, zl, Dr, Ds, Dt)
    nxl, nyl, nzl, _, Fsl, _ = normals_surface(xl, yl, zl, Dr, Ds, Dt, ref['fmask'], Nfp)
    vMl, vPl, EToE_l, _ = build_face_connectivity(E_l[:, :4], xl, yl, zl, ref['fmask'], Nfp)
    c_opsl = build_curved_operators(VX, E_l, np.where(is_cl)[0], ref)
    sxpl, sypl, szpl, _ = build_pml_profiles(xl, yl, zl, 80.0, 80.0, 80.0, 40.0)
    opl = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
               rx=rxl, ry=ryl, rz=rzl, sx=sxl, sy=syl, sz=szl, tx=txl, ty=tyl, tz=tzl,
               nx=nxl, ny=nyl, nz=nzl, Fscale=Fsl, vmapM=vMl, vmapP=vPl, mapB=(vMl == vPl),
               K=K, Np=Np, Nfp=Nfp)
    src_lc = dict(xm=xl[m_l], ym=yl[m_l], zm=zl[m_l], v=0.4, x0=0.0, y0=18.0, sigma=5.0,
                  q=-1.0, t_center=10.0, ramp_len=5.0, profile="gaussian", theta_deg=25.0, erf=sp_erf)
    src_lg = dict(src_lc, erf=cp_erf)
    ws_lc = LTSDGTDWorkspace(
        opl, tiers=tiers_l, tier_starts=ts_l, tier_ends=te_l, EToE=EToE_l,
        metal_mask=m_l, pml_mask=p_l, wp2=0.01, gamma=0.02, bc="silver-muller", absorber="pml",
        pml_coeffs=CFSUPML(sxpl, sypl, szpl, p_l, alpha=5e-4, xp=np, dtype=dtype).coeffs,
        pml_alpha=5e-4, src_params=src_lc, curved_ops=c_opsl, xp=np, dtype=dtype)
    ws_lg = LTSDGTDWorkspace(
        opl, tiers=tiers_l, tier_starts=ts_l, tier_ends=te_l, EToE=EToE_l,
        metal_mask=m_l, pml_mask=p_l, wp2=0.01, gamma=0.02, bc="silver-muller", absorber="pml",
        pml_coeffs=CFSUPML(sxpl, sypl, szpl, p_l, alpha=5e-4, xp=cp, dtype=dtype).coeffs,
        pml_alpha=5e-4, src_params=src_lg, curved_ops=c_opsl, xp=cp, dtype=dtype)
    tc_c = tc_g = 0.0
    for _ in range(4):
        tc_c = ws_lc.step_macro(tc_c, 0.05)
        tc_g = ws_lg.step_macro(tc_g, 0.05)
    cp.cuda.Stream.null.synchronize()
    err_l = np.linalg.norm(cp.asnumpy(ws_lg.U) - ws_lc.U) / np.linalg.norm(ws_lc.U)
    print(f"[verify] LTSDGTDWorkspace ({ws_lc.n_tiers} tiers, curved+PML+oblique) GPU vs CPU rel_err = {err_l:.3e} -> {'PASS' if err_l < tol else 'FAIL'}", flush=True)
    if err_l >= tol:
        raise RuntimeError(f"LTS GPU/CPU mismatch: {err_l:.3e}")


def _bench_lts_on_mesh(mesh_path, lts_tiers, steps, dtype, xp, gpu, _erf,
                       L_wire=L_WIRE, R_wire=R_WIRE):
    """Benchmark global RK4 baseline + Multirate AB3-LTS across tier counts on a mesh."""
    ref = build_reference_full(ORDER)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt = ref['Dr'], ref['Ds'], ref['Dt']

    VX, EToV_raw, metal_raw = read_tets(mesh_path, L_wire=L_wire, R_wire=R_wire)
    is_tet10 = (EToV_raw.shape[1] == 10)
    EToV_raw, _ = orient_tet10(VX, EToV_raw) if is_tet10 else orient_tets(VX, EToV_raw)
    hx, hy, hz = [float(np.abs(VX[:, i]).max()) for i in range(3)]
    vc = VX[EToV_raw[:, :4]]
    pml_raw = np.any(
        (np.abs(vc[:, :, 0]) > hx - PML_NM)
        | (np.abs(vc[:, :, 1]) > hy - PML_NM)
        | (np.abs(vc[:, :, 2]) > hz - PML_NM),
        axis=1,
    )
    _, EToV_b, metal_b, pml_b, K_m, K_p = reorder_elements(EToV_raw, metal_raw, pml_raw)
    EToV = EToV_b[:, :4]
    K = len(EToV)
    r_in = _insphere(VX, EToV)
    r_ratio = float(r_in.max() / r_in.min())
    dt_rk4 = C_CFL * float(r_in.min()) / (ORDER + 1) ** 2
    nsteps_200 = int(200.0 * c_phys / dt_rk4)
    print(f"\n[mesh '{mesh_path}'] K={K}, r_min={r_in.min():.3f} nm, "
          f"r_max={r_in.max():.2f} nm (ratio={r_ratio:.1f}x)", flush=True)

    # Global RK4 baseline on this mesh
    if is_tet10:
        is_c, _ = detect_curved_tets(VX, EToV_b)
        x, y, z = build_nodes_tet10(VX, EToV_b, ref)
        c_ops = build_curved_operators(VX, EToV_b, np.where(is_c)[0], ref)
    else:
        x, y, z = build_nodes_highorder(VX, EToV, ref)
        c_ops = None
    rx, ry, rz, sx, sy, sz, tx, ty, tz, _ = geometric_factors(x, y, z, Dr, Ds, Dt)
    nx, ny, nz, _, Fs, _ = normals_surface(x, y, z, Dr, Ds, Dt, ref['fmask'], Nfp)
    vM, vP, EToE_b, _ = build_face_connectivity(EToV, x, y, z, ref['fmask'], Nfp)
    sig_x, sig_y, sig_z, _ = build_pml_profiles(x, y, z, hx, hy, hz, PML_NM, PML_SIGMA_MAX)
    pml_coeffs = CFSUPML(sig_x, sig_y, sig_z, pml_b, alpha=PML_ALPHA, xp=xp, dtype=dtype).coeffs
    op = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=ref['LIFT'],
              rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
              nx=nx, ny=ny, nz=nz, Fscale=Fs, vmapM=vM, vmapP=vP, mapB=(vM == vP),
              K=K, Np=Np, Nfp=Nfp)
    src0 = dict(xm=x[:K_m], ym=y[:K_m], zm=z[:K_m], v=SRC_V, x0=0.0, y0=R_WIRE + SRC_B,
                sigma=SIGMA_E, q=Q_AMP, t_center=15.0 * c_phys, ramp_len=5.0 * c_phys,
                profile="gaussian", theta_deg=0.0, erf=_erf)
    ws1 = FastDGTDWorkspace(
        op, K_metal=K_m, K_phys=K_p, wp2=WP2, gamma=GAMMA,
        bc="silver-muller", absorber="pml", pml_coeffs=pml_coeffs,
        pml_alpha=PML_ALPHA, src_params=src0, curved_ops=c_ops, xp=xp, dtype=dtype,
    )
    for s in range(3):
        for i in range(5):
            ws1.compute_rhs((s + RK4C[i]) * dt_rk4)
            ws1.rk4_stage_update(RK4A[i], RK4B[i], dt_rk4)
    if gpu:
        xp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for s in range(steps):
        for i in range(5):
            ws1.compute_rhs((s + 3 + RK4C[i]) * dt_rk4)
            ws1.rk4_stage_update(RK4A[i], RK4B[i], dt_rk4)
    if gpu:
        xp.cuda.Stream.null.synchronize()
    base_rate = steps / (time.perf_counter() - t0)
    base_hrs = nsteps_200 / base_rate / 3600.0
    print(f"  Global RK4 baseline: {base_rate:.2f} step/s ({base_hrs:.2f} h / 200fs)", flush=True)
    del ws1
    if gpu:
        xp.get_default_memory_pool().free_all_blocks()

    dt0_ab3 = (0.70 / 3.34) * dt_rk4
    rows = []
    for max_t in lts_tiers:
        tiers_raw, work_frac = assign_lts_tiers(r_in, EToE_b, max_tiers=max_t)
        _, EToV_l, metal_l, pml_l, tiers_l, t_s, t_e = reorder_elements_lts(
            EToV_b, metal_b, pml_b, tiers_raw
        )
        EToV4_l = EToV_l[:, :4]
        if is_tet10:
            is_c_l, _ = detect_curved_tets(VX, EToV_l)
            xl, yl, zl = build_nodes_tet10(VX, EToV_l, ref)
            c_ops_l = build_curved_operators(VX, EToV_l, np.where(is_c_l)[0], ref)
        else:
            xl, yl, zl = build_nodes_highorder(VX, EToV4_l, ref)
            c_ops_l = None
        rxl, ryl, rzl, sxl, syl, szl, txl, tyl, tzl, _ = geometric_factors(xl, yl, zl, Dr, Ds, Dt)
        nxl, nyl, nzl, _, Fsl, _ = normals_surface(xl, yl, zl, Dr, Ds, Dt, ref['fmask'], Nfp)
        vMl, vPl, EToE_l, _ = build_face_connectivity(EToV4_l, xl, yl, zl, ref['fmask'], Nfp)
        sxl_p, syl_p, szl_p, _ = build_pml_profiles(xl, yl, zl, hx, hy, hz, PML_NM, PML_SIGMA_MAX)
        pml_c_l = CFSUPML(sxl_p, syl_p, szl_p, pml_l, alpha=PML_ALPHA, xp=xp, dtype=dtype).coeffs
        op_l = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=ref['LIFT'],
                    rx=rxl, ry=ryl, rz=rzl, sx=sxl, sy=syl, sz=szl, tx=txl, ty=tyl, tz=tzl,
                    nx=nxl, ny=nyl, nz=nzl, Fscale=Fsl,
                    vmapM=vMl, vmapP=vPl, mapB=(vMl == vPl), K=K, Np=Np, Nfp=Nfp)
        src_l = dict(xm=xl[metal_l], ym=yl[metal_l], zm=zl[metal_l],
                     v=SRC_V, x0=0.0, y0=R_WIRE + SRC_B, sigma=SIGMA_E, q=Q_AMP,
                     t_center=15.0 * c_phys, ramp_len=5.0 * c_phys,
                     profile="gaussian", theta_deg=0.0, erf=_erf)
        ws_l = LTSDGTDWorkspace(
            op_l, tiers=tiers_l, tier_starts=t_s, tier_ends=t_e, EToE=EToE_l,
            metal_mask=metal_l, pml_mask=pml_l, wp2=WP2, gamma=GAMMA,
            bc="silver-muller", absorber="pml", pml_coeffs=pml_c_l,
            pml_alpha=PML_ALPHA, src_params=src_l, curved_ops=c_ops_l,
            xp=xp, dtype=dtype,
        )
        n_sub = ws_l.substeps_per_macro
        n_macro = max(3, (steps * 5) // n_sub)
        t_cur = 0.0
        for _ in range(2):
            t_cur = ws_l.step_macro(t_cur, dt0_ab3)
        if gpu:
            xp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_macro):
            t_cur = ws_l.step_macro(t_cur, dt0_ab3)
        if gpu:
            xp.cuda.Stream.null.synchronize()
        el = time.perf_counter() - t0
        sim_fs = (n_macro * n_sub * dt0_ab3) / c_phys
        hrs_200 = (200.0 / sim_fs) * (el / 3600.0)
        counts = [int(t_e[l] - t_s[l]) for l in range(ws_l.n_tiers)]
        sp = base_hrs / hrs_200
        print(f"  LTS-AB3 ({ws_l.n_tiers} tiers, work={work_frac:.3f}, counts={counts}): "
              f"{hrs_200:.2f} h / 200fs ({sp:.2f}x vs RK4)", flush=True)
        rows.append(dict(
            n_tiers=int(ws_l.n_tiers), work_frac=float(work_frac),
            counts=counts, hrs_200fs=float(hrs_200), speedup_vs_rk4=float(sp),
            r_min_nm=float(r_in.min()), r_max_nm=float(r_in.max()),
        ))
        del ws_l
        if gpu:
            xp.get_default_memory_pool().free_all_blocks()
    return base_hrs, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh", nargs="?", default="paper_mesh.msh")
    ap.add_argument("--dimer-mesh", default=None,
                    help="optional 5 nm nanogap dimer mesh for multiscale LTS scaling")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--lts-tiers", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--dimer-tiers", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--scan-dir", default="scan_out")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    if a.scan_dir and os.path.isdir(a.scan_dir):
        benchmark_harmonic_on_real_scan(a.scan_dir, x0_nm=360.0)

    try:
        import cupy as cp
        from cupyx.scipy.special import erf as _erf
        xp = cp
        gpu = True
    except Exception:
        from scipy.special import erf as _erf
        cp = None
        xp = np
        gpu = False

    dtype = np.float32 if a.fp32 else np.float64
    if gpu:
        verify_gpu_kernels(cp, dtype)
    ref = build_reference_full(ORDER)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt = ref['Dr'], ref['Ds'], ref['Dt']

    VX, EToV_raw, metal_raw = read_tets(a.mesh, L_wire=L_WIRE, R_wire=R_WIRE)
    is_tet10 = (EToV_raw.shape[1] == 10)
    EToV_raw, _ = orient_tet10(VX, EToV_raw) if is_tet10 else orient_tets(VX, EToV_raw)
    hx, hy, hz = [float(np.abs(VX[:, i]).max()) for i in range(3)]
    vc = VX[EToV_raw[:, :4]]
    pml_raw = np.any(
        (np.abs(vc[:, :, 0]) > hx - PML_NM)
        | (np.abs(vc[:, :, 1]) > hy - PML_NM)
        | (np.abs(vc[:, :, 2]) > hz - PML_NM),
        axis=1,
    )

    # ---- Algorithm 1: Batched Multi-Trajectory Benchmark
    print("\n=== Algorithm 1: Batched Multi-Trajectory GPU-DGTD ===")
    _, EToV_b, metal_b, pml_b, K_m, K_p = reorder_elements(EToV_raw, metal_raw, pml_raw)
    EToV = EToV_b[:, :4]
    K = len(EToV)
    if is_tet10:
        is_c, _ = detect_curved_tets(VX, EToV_b)
        x, y, z = build_nodes_tet10(VX, EToV_b, ref)
        c_ops = build_curved_operators(VX, EToV_b, np.where(is_c)[0], ref)
    else:
        x, y, z = build_nodes_highorder(VX, EToV, ref)
        c_ops = None
    rx, ry, rz, sx, sy, sz, tx, ty, tz, _ = geometric_factors(x, y, z, Dr, Ds, Dt)
    nx, ny, nz, _, Fs, _ = normals_surface(x, y, z, Dr, Ds, Dt, ref['fmask'], Nfp)
    vM, vP, EToE_b, _ = build_face_connectivity(EToV, x, y, z, ref['fmask'], Nfp)
    mapB = (vM == vP)
    sig_x, sig_y, sig_z, _ = build_pml_profiles(x, y, z, hx, hy, hz, PML_NM, PML_SIGMA_MAX)
    pml_coeffs = CFSUPML(sig_x, sig_y, sig_z, pml_b, alpha=PML_ALPHA, xp=xp, dtype=dtype).coeffs
    op = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=ref['LIFT'],
              rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
              nx=nx, ny=ny, nz=nz, Fscale=Fs, vmapM=vM, vmapP=vP, mapB=mapB,
              K=K, Np=Np, Nfp=Nfp)

    r_in = _insphere(VX, EToV)
    dt_rk4 = C_CFL * float(r_in.min()) / (ORDER + 1) ** 2
    nsteps_200 = int(200.0 * c_phys / dt_rk4)

    # Baseline B=1 FastDGTDWorkspace
    src0 = dict(xm=x[:K_m], ym=y[:K_m], zm=z[:K_m], v=SRC_V, x0=360.0, y0=R_WIRE + SRC_B,
                sigma=SIGMA_E, q=Q_AMP, t_center=15.0 * c_phys, ramp_len=5.0 * c_phys,
                profile="gaussian", theta_deg=0.0, erf=_erf)
    ws1 = FastDGTDWorkspace(
        op, K_metal=K_m, K_phys=K_p, wp2=WP2, gamma=GAMMA,
        bc="silver-muller", absorber="pml", pml_coeffs=pml_coeffs,
        pml_alpha=PML_ALPHA, src_params=src0, curved_ops=c_ops, xp=xp, dtype=dtype,
    )
    for s in range(3):
        for i in range(5):
            ws1.compute_rhs((s + RK4C[i]) * dt_rk4)
            ws1.rk4_stage_update(RK4A[i], RK4B[i], dt_rk4)
    if gpu:
        cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for s in range(a.steps):
        for i in range(5):
            ws1.compute_rhs((s + 3 + RK4C[i]) * dt_rk4)
            ws1.rk4_stage_update(RK4A[i], RK4B[i], dt_rk4)
    if gpu:
        cp.cuda.Stream.null.synchronize()
    base_rate = a.steps / (time.perf_counter() - t0)
    print(f"  Baseline FastDGTDWorkspace (B=1): {base_rate:6.2f} traj-step/s "
          f"({nsteps_200 / base_rate / 3600:.2f} h / 200fs-traj)")
    del ws1
    if gpu:
        cp.get_default_memory_pool().free_all_blocks()

    batched_rows = []
    for B in a.batches:
        trajs = [
            dict(x0=float(100.0 * b), y0=R_WIRE + SRC_B, theta_deg=float(10.0 * b),
                 v=SRC_V, sigma=SIGMA_E, q=Q_AMP, t_center=15.0 * c_phys,
                 ramp_len=5.0 * c_phys, profile="gaussian", erf=_erf)
            for b in range(B)
        ]
        ws_b = BatchedDGTDWorkspace(
            op, B=B, K_metal=K_m, K_phys=K_p, wp2=WP2, gamma=GAMMA,
            bc="silver-muller", absorber="pml", pml_coeffs=pml_coeffs,
            pml_alpha=PML_ALPHA, metal_coords=(x[:K_m], y[:K_m], z[:K_m]),
            src_list=trajs, curved_ops=c_ops, xp=xp, dtype=dtype,
        )
        for s in range(3):
            for i in range(5):
                ws_b.compute_rhs((s + RK4C[i]) * dt_rk4)
                ws_b.rk4_stage_update(RK4A[i], RK4B[i], dt_rk4)
        if gpu:
            cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        for s in range(a.steps):
            for i in range(5):
                ws_b.compute_rhs((s + 3 + RK4C[i]) * dt_rk4)
                ws_b.rk4_stage_update(RK4A[i], RK4B[i], dt_rk4)
        if gpu:
            cp.cuda.Stream.null.synchronize()
        el = time.perf_counter() - t0
        agg_rate = B * a.steps / el
        vram_mb = (cp.get_default_memory_pool().used_bytes() / (1024 ** 2)) if gpu else 0.0
        print(f"  BatchedDGTDWorkspace (B={B}):     {agg_rate:6.2f} traj-step/s "
              f"({agg_rate / base_rate:.2f}x vs B=1, "
              f"{nsteps_200 / agg_rate / 3600:.2f} h/traj, VRAM={vram_mb:.0f} MiB)", flush=True)
        batched_rows.append(dict(
            B=int(B), agg_traj_step_s=float(agg_rate),
            speedup_vs_rk4=float(agg_rate / base_rate),
            hrs_200fs=float(nsteps_200 / agg_rate / 3600.0),
            vram_mib=float(vram_mb),
        ))
        del ws_b
        if gpu:
            cp.get_default_memory_pool().free_all_blocks()

    # ---- Algorithm 2: Multirate AB3 Local Time Stepping Benchmark (single wire + optional dimer)
    print("\n=== Algorithm 2: Multirate AB3 Local Time Stepping (LTS) ===", flush=True)
    base_single_hrs, lts_single_rows = _bench_lts_on_mesh(
        a.mesh, a.lts_tiers, a.steps, dtype, xp, gpu, _erf
    )
    lts_dimer_rows = []
    base_dimer_hrs = None
    if a.dimer_mesh and os.path.exists(a.dimer_mesh):
        base_dimer_hrs, lts_dimer_rows = _bench_lts_on_mesh(
            a.dimer_mesh, a.dimer_tiers, a.steps, dtype, xp, gpu, _erf
        )

    if a.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(a.json_out)), exist_ok=True)
        payload = dict(
            baseline_rk4_200fs_h=float(base_single_hrs),
            baseline_rk4_dimer_200fs_h=float(base_dimer_hrs) if base_dimer_hrs else None,
            batched_single=batched_rows,
            lts_single=lts_single_rows,
            lts_dimer=lts_dimer_rows,
        )
        with open(a.json_out, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\nSaved structured benchmark results -> {a.json_out}", flush=True)


if __name__ == "__main__":
    main()
