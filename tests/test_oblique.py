"""
Tests for oblique-incidence fast-electron excitation (source.py, kernels.py,
and Doppler-shifted return_time in analysis.py).
"""
import numpy as np
from scipy.special import erf

from dgtd import build_reference_full, geometric_factors, normals_surface, orient_tets
from dgtd.analysis import C_NM_PER_FS, return_time
from dgtd.dg_connect import build_face_connectivity
from dgtd.kernels import FastDGTDWorkspace, reorder_elements
from dgtd.pml import CFSUPML, build_pml_profiles
from dgtd.solver import RK4A, RK4B, RK4C, build_nodes_highorder, make_rhs
from dgtd.source import make_incident_field


def test_oblique_source_rotation_invariance_and_theta0_identity():
    """
    A Lorentz-boosted Gaussian charge tilted by angle theta in the xz-plane
    must equal the rotated normal-incidence field evaluated at rotated points.
    """
    rng = np.random.default_rng(11)
    pts = rng.uniform(-80.0, 80.0, size=(50, 3))
    x0, y0 = 12.0, 20.0
    v, sig, q, tc, rlen = 0.4, 5.0, -1.0, 30.0, 10.0

    # 1. theta = 0 matches default identically
    E0_def = make_incident_field(pts[:, 0], pts[:, 1], pts[:, 2],
                                 v=v, x0=x0, y0=y0, sigma=sig, q=q,
                                 t_center=tc, ramp_len=rlen)
    E0_z = make_incident_field(pts[:, 0], pts[:, 1], pts[:, 2],
                               v=v, x0=x0, y0=y0, sigma=sig, q=q,
                               t_center=tc, ramp_len=rlen, theta_deg=0.0)
    for t in (5.0, 30.0, 55.0):
        for a, b in zip(E0_def(t), E0_z(t)):
            np.testing.assert_allclose(a, b, rtol=0, atol=0)

    # 2. Rotation invariance for arbitrary theta = 37 degrees
    th_deg = 37.0
    th = np.deg2rad(th_deg)
    c, s = np.cos(th), np.sin(th)
    E_obl = make_incident_field(pts[:, 0], pts[:, 1], pts[:, 2],
                                v=v, x0=x0, y0=y0, sigma=sig, q=q,
                                t_center=tc, ramp_len=rlen, theta_deg=th_deg)
    # Rotate (x - x0, z) into the beam frame where velocity is along +z'
    dx0 = pts[:, 0] - x0
    xp_rot = dx0 * c - pts[:, 2] * s
    zp_rot = dx0 * s + pts[:, 2] * c
    E_ref = make_incident_field(xp_rot, pts[:, 1], zp_rot,
                                v=v, x0=0.0, y0=y0, sigma=sig, q=q,
                                t_center=tc, ramp_len=rlen, theta_deg=0.0)
    for t in (8.0, 30.0, 62.0):
        Ex, Ey, Ez = E_obl(t)
        Erx, Ery, Erz = E_ref(t)
        # Rotate field back to lab frame: Ex = Erx*c + Erz*s, Ez = -Erx*s + Erz*c
        np.testing.assert_allclose(Ex, Erx * c + Erz * s, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(Ey, Ery, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(Ez, -Erx * s + Erz * c, rtol=1e-13, atol=1e-15)


def test_oblique_workspace_matches_reference_make_rhs():
    """FastDGTDWorkspace with theta_deg=45 matches make_rhs to <1e-12."""
    n = 3
    g = np.linspace(-60.0, 60.0, n + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
    VX = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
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
    EToV, _ = orient_tets(VX, np.array(tets, dtype=np.int64))
    ref = build_reference_full(2)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt, LIFT = ref['Dr'], ref['Ds'], ref['Dt'], ref['LIFT']
    x, y, z = build_nodes_highorder(VX, EToV, ref)
    _, _, _, pml_el = build_pml_profiles(x, y, z, 60, 60, 60, 30.0)
    cen = VX[EToV].mean(axis=1)
    metal = (~pml_el) & (np.max(np.abs(cen), axis=1) < 20.0)
    _, EToV, metal, pml_el, K_m, K_p = reorder_elements(EToV, metal, pml_el)
    K = len(EToV)
    x, y, z = build_nodes_highorder(VX, EToV, ref)
    rx, ry, rz, sx, sy, sz, tx, ty, tz, _ = geometric_factors(x, y, z, Dr, Ds, Dt)
    nx, ny, nz, _, Fs, _ = normals_surface(x, y, z, Dr, Ds, Dt, ref['fmask'], Nfp)
    vM, vP, _, _ = build_face_connectivity(EToV, x, y, z, ref['fmask'], Nfp)
    mapB = (vM == vP)
    sig_x, sig_y, sig_z, _ = build_pml_profiles(x, y, z, 60, 60, 60, 30.0)
    pml_ref = CFSUPML(sig_x, sig_y, sig_z, pml_el, alpha=5e-4, xp=np)

    op = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
              rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
              nx=nx, ny=ny, nz=nz, Fscale=Fs,
              vmapM=vM.ravel(), vmapP=vP.ravel(), mapB=mapB, K=K, Np=Np, Nfp=Nfp)
    E_inc = make_incident_field(x[:K_m], y[:K_m], z[:K_m],
                                v=0.4, x0=5.0, y0=25.0, sigma=5.0, q=-1.0,
                                t_center=20.0, ramp_len=10.0, theta_deg=45.0,
                                xp=np, erf=erf)
    rhs_ref = make_rhs(op, dict(metal_elems=metal, wp2=0.01, gamma=0.02,
                                bc="silver-muller", pml=pml_ref, sigma=None,
                                E_inc=E_inc, xp=np))
    ws = FastDGTDWorkspace(
        op, K_metal=K_m, K_phys=K_p, wp2=0.01, gamma=0.02,
        bc="silver-muller", absorber="pml", pml_coeffs=pml_ref.coeffs,
        pml_alpha=5e-4,
        src_params=dict(xm=x[:K_m], ym=y[:K_m], zm=z[:K_m],
                        v=0.4, x0=5.0, y0=25.0, sigma=5.0, q=-1.0,
                        t_center=20.0, ramp_len=10.0, profile="gaussian",
                        theta_deg=45.0, erf=erf),
        xp=np, dtype=np.float64,
    )

    F = [np.zeros((K, Np)) for _ in range(9)]
    res = [np.zeros((K, Np)) for _ in range(9)]
    P = pml_ref.allocate_aux()
    resP = pml_ref.allocate_aux()
    dt = 0.5
    for step in range(4):
        for i in range(5):
            t_st = (step + RK4C[i]) * dt
            rh, dP = rhs_ref(*F, t_st, pml_aux=P)
            for q in range(len(P)):
                resP[q] = RK4A[i] * resP[q] + dt * dP[q]
                P[q] += RK4B[i] * resP[q]
            for q in range(9):
                res[q] = RK4A[i] * res[q] + dt * rh[q]
                F[q] += RK4B[i] * res[q]
            ws.compute_rhs(t_st)
            ws.rk4_stage_update(RK4A[i], RK4B[i], dt)

    for c in range(6):
        np.testing.assert_allclose(ws.U[c], F[c], rtol=1e-11, atol=1e-13)


def test_oblique_return_time_pythagorean_and_doppler_shift():
    """
    Generalized oblique return_time satisfies exact light-cone geometry and
    predicts earlier return when flying toward the forward cap (theta > 0).
    """
    L_nm, x0, v, vg, delta = 1200.0, 200.0, 0.4, 0.5, 1.0
    t_norm, _, _ = return_time(x0, L_nm, v, vg, delta_fs=delta, theta_deg=0.0, cap="right")
    t_fwd, t1_f, t2_f = return_time(x0, L_nm, v, vg, delta_fs=delta, theta_deg=45.0, cap="right")
    t_bwd, t1_b, t2_b = return_time(x0, L_nm, v, vg, delta_fs=delta, theta_deg=-45.0, cap="right")

    # Flying toward the right cap (+45 deg) makes the cap reflection catch the electron earlier
    assert t_fwd < t_norm < t_bwd

    # Exact oblique Pythagorean identity for both signs
    dx_fs = (0.5 * L_nm - x0) / C_NM_PER_FS
    for th_deg, t_arr, t2 in [(45.0, t_fwd, t2_f), (-45.0, t_bwd, t2_b)]:
        th = np.deg2rad(th_deg)
        xe = v * np.sin(th) * t_arr
        ze = v * np.cos(th) * t_arr
        np.testing.assert_allclose((xe - dx_fs) ** 2 + ze ** 2, t2 ** 2, rtol=1e-12)


def test_postprocess_oblique_trajectory_overlay():
    """Movie overlay plots the tilted trajectory and marker for oblique runs and handles None."""
    import matplotlib.pyplot as plt
    from dgtd.postprocess import _draw_electron_trajectory

    fig, ax = plt.subplots()
    tp, v, x0_um, theta_deg = -5.0, 0.4, 0.2, 60.0
    _draw_electron_trajectory(ax, tp, v, x0_um, theta_deg, (-1.2, 1.2), (-0.8, 0.8))
    assert len(ax.lines) == 2
    guide, marker = ax.lines
    th = np.deg2rad(theta_deg)
    s_e = v * C_NM_PER_FS * tp / 1000.0
    np.testing.assert_allclose(marker.get_xdata(), [x0_um + s_e * np.sin(th)], rtol=1e-12)
    np.testing.assert_allclose(marker.get_ydata(), [s_e * np.cos(th)], rtol=1e-12)
    # Guide line slope matches sin(theta) / cos(theta)
    gx, gz = guide.get_xdata(), guide.get_ydata()
    np.testing.assert_allclose(gx[1] - gx[0], 6.0 * np.sin(th), rtol=1e-12)
    np.testing.assert_allclose(gz[1] - gz[0], 6.0 * np.cos(th), rtol=1e-12)
    plt.close(fig)

    # Legacy runs with theta_deg=None default cleanly to vertical (0 deg)
    fig, ax = plt.subplots()
    _draw_electron_trajectory(ax, tp, v, x0_um, None, (-1.2, 1.2), (-0.8, 0.8))
    marker = ax.lines[1]
    np.testing.assert_allclose(marker.get_xdata(), [x0_um], rtol=1e-12)
    np.testing.assert_allclose(marker.get_ydata(), [s_e], rtol=1e-12)
    plt.close(fig)

