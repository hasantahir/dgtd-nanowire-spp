"""
Equivalence and precision tests for the HPC batched-GEMM / fused-kernel engine
(kernels.py), FP32 source safety (source.py), and parallel frame rendering.
"""
import json
import numpy as np
import pytest
from scipy.special import erf

from dgtd import build_reference_full, geometric_factors, normals_surface, orient_tets
from dgtd.dg_connect import build_face_connectivity
from dgtd.kernels import FastDGTDWorkspace, reorder_elements
from dgtd.pml import CFSUPML, build_pml_profiles
from dgtd.postprocess import make_frames
from dgtd.solver import RK4A, RK4B, RK4C, build_nodes_highorder, make_rhs
from dgtd.source import make_incident_field


def _cube_mesh(n=3, size=120.0):
    g = np.linspace(-size / 2, size / 2, n + 1)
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
    return VX, EToV


def test_reorder_elements_contiguous_and_overlap_guard():
    EToV = np.arange(20).reshape(5, 4)
    metal = np.array([False, True, False, True, False])
    pml = np.array([True, False, False, False, True])
    perm, E_ord, m_ord, p_ord, K_m, K_p = reorder_elements(EToV, metal, pml)
    assert K_m == 2 and K_p == 3
    assert m_ord[:K_m].all() and not m_ord[K_m:].any()
    assert p_ord[K_p:].all() and not p_ord[:K_p].any()
    np.testing.assert_array_equal(E_ord, EToV[perm])

    with pytest.raises(ValueError, match="overlap"):
        reorder_elements(EToV, metal, metal)


@pytest.mark.parametrize("bc,absorber,profile", [
    ("silver-muller", "pml", "gaussian"),
    ("pec", "pml", "plummer"),
    ("silver-muller", "sponge", "gaussian"),
])
def test_fast_workspace_matches_reference_rhs_and_rk4(bc, absorber, profile):
    """
    Reordered FastDGTDWorkspace must reproduce reference make_rhs on the
    original element ordering to machine precision (<1e-12) over 10 RK4 steps.
    """
    N = 2
    VX, EToV_orig = _cube_mesh(n=3, size=120.0)
    ref = build_reference_full(N)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt, LIFT = ref['Dr'], ref['Ds'], ref['Dt'], ref['LIFT']
    K = len(EToV_orig)

    # --- Reference path on original element order ---
    x0, y0, z0 = build_nodes_highorder(VX, EToV_orig, ref)
    rx0, ry0, rz0, sx0, sy0, sz0, tx0, ty0, tz0, _ = geometric_factors(x0, y0, z0, Dr, Ds, Dt)
    nx0, ny0, nz0, _, Fs0, _ = normals_surface(x0, y0, z0, Dr, Ds, Dt, ref['fmask'], Nfp)
    vM0, vP0, _, _ = build_face_connectivity(EToV_orig, x0, y0, z0, ref['fmask'], Nfp)
    mapB0 = (vM0 == vP0)

    sig_x0, sig_y0, sig_z0, pml_el0 = build_pml_profiles(
        x0, y0, z0, 60.0, 60.0, 60.0, pml_nm=30.0, sigma_max=0.09, grade=3)
    cen0 = VX[EToV_orig].mean(axis=1)
    metal0 = (~pml_el0) & (np.max(np.abs(cen0), axis=1) < 20.0)

    pml_ref = CFSUPML(sig_x0, sig_y0, sig_z0, pml_el0, alpha=5e-4, xp=np) if absorber == "pml" else None
    sponge0 = (0.15 * ((np.maximum(0.0, np.abs(x0) - 30.0) / 30.0) ** 3
                       + (np.maximum(0.0, np.abs(y0) - 30.0) / 30.0) ** 3
                       + (np.maximum(0.0, np.abs(z0) - 30.0) / 30.0) ** 3)
               if absorber == "sponge" else None)

    E_inc0 = make_incident_field(
        x0[metal0], y0[metal0], z0[metal0], v=0.4, x0=0.0, y0=25.0, sigma=5.0,
        q=-1.0, t_center=20.0, ramp_len=10.0, profile=profile, xp=np, erf=erf)
    op0 = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
               rx=rx0, ry=ry0, rz=rz0, sx=sx0, sy=sy0, sz=sz0, tx=tx0, ty=ty0, tz=tz0,
               nx=nx0, ny=ny0, nz=nz0, Fscale=Fs0,
               vmapM=vM0.ravel(), vmapP=vP0.ravel(), mapB=mapB0, K=K, Np=Np, Nfp=Nfp)
    phys0 = dict(metal_elems=metal0, wp2=0.01, gamma=0.02, bc=bc,
                 pml=pml_ref, sigma=sponge0, E_inc=E_inc0, xp=np)
    rhs0 = make_rhs(op0, phys0)

    # --- Reordered FastDGTDWorkspace path ---
    pml_init = pml_el0 if absorber == "pml" else np.zeros(K, dtype=bool)
    perm, EToV_f, metal_f, _, K_m, K_p = reorder_elements(EToV_orig, metal0, pml_init)
    x1, y1, z1 = build_nodes_highorder(VX, EToV_f, ref)
    rx1, ry1, rz1, sx1, sy1, sz1, tx1, ty1, tz1, _ = geometric_factors(x1, y1, z1, Dr, Ds, Dt)
    nx1, ny1, nz1, _, Fs1, _ = normals_surface(x1, y1, z1, Dr, Ds, Dt, ref['fmask'], Nfp)
    vM1, vP1, _, _ = build_face_connectivity(EToV_f, x1, y1, z1, ref['fmask'], Nfp)
    mapB1 = (vM1 == vP1)

    pml_coeffs = None
    sponge1 = None
    if absorber == "pml":
        sig_x1, sig_y1, sig_z1, _ = build_pml_profiles(
            x1, y1, z1, 60.0, 60.0, 60.0, pml_nm=30.0, sigma_max=0.09, grade=3)
        pmask = np.zeros(K, dtype=bool); pmask[K_p:] = True
        pml_coeffs = CFSUPML(sig_x1, sig_y1, sig_z1, pmask, alpha=5e-4, xp=np).coeffs
    else:
        sponge1 = sponge0[perm]

    op1 = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
               rx=rx1, ry=ry1, rz=rz1, sx=sx1, sy=sy1, sz=sz1, tx=tx1, ty=ty1, tz=tz1,
               nx=nx1, ny=ny1, nz=nz1, Fscale=Fs1,
               vmapM=vM1, vmapP=vP1, mapB=mapB1, K=K, Np=Np, Nfp=Nfp)
    src_params = dict(xm=x1[:K_m], ym=y1[:K_m], zm=z1[:K_m],
                      v=0.4, x0=0.0, y0=25.0, sigma=5.0, q=-1.0,
                      t_center=20.0, ramp_len=10.0, profile=profile, erf=erf)
    ws = FastDGTDWorkspace(
        op1, K_metal=K_m, K_phys=K_p, wp2=0.01, gamma=0.02,
        bc=bc, absorber=absorber, pml_coeffs=pml_coeffs, pml_alpha=5e-4,
        sponge_sigma=sponge1, src_params=src_params, xp=np, dtype=np.float64,
    )

    # Integrate 10 RK4 steps with both engines
    F0 = [np.zeros((K, Np)) for _ in range(9)]
    res0 = [np.zeros((K, Np)) for _ in range(9)]
    P0 = pml_ref.allocate_aux() if pml_ref is not None else None
    resP0 = pml_ref.allocate_aux() if pml_ref is not None else None

    dt = 0.5
    for step in range(10):
        tsim = step * dt
        for i in range(5):
            t_st = tsim + RK4C[i] * dt
            if pml_ref is not None:
                rh, dP = rhs0(*F0, t_st, pml_aux=P0)
                for q in range(len(P0)):
                    resP0[q] = RK4A[i] * resP0[q] + dt * dP[q]
                    P0[q] += RK4B[i] * resP0[q]
            else:
                rh = rhs0(*F0, t_st)
            for q in range(9):
                res0[q] = RK4A[i] * res0[q] + dt * rh[q]
                F0[q] += RK4B[i] * res0[q]

            ws.compute_rhs(t_st)
            ws.rk4_stage_update(RK4A[i], RK4B[i], dt)

    # Compare all 6 EM fields (permuted to match) and Drude current J
    for c in range(6):
        np.testing.assert_allclose(ws.U[c], F0[c][perm], rtol=1e-11, atol=1e-13)
    for c in range(3):
        np.testing.assert_allclose(ws.J[c], F0[6 + c][perm[:K_m]], rtol=1e-11, atol=1e-13)


def test_fp32_source_and_workspace_stay_float32_and_finite():
    """FP32 path must not underflow 1e-300 -> NaN at r=0 or silently upcast to float64."""
    pts = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [30.0, 10.0, -5.0]], dtype=np.float32)
    E_inc = make_incident_field(
        pts[:, 0], pts[:, 1], pts[:, 2], v=0.4, x0=0.0, y0=0.0,
        sigma=5.0, q=-1.0, t_center=100.0, profile="gaussian", xp=np, erf=erf)
    Ex, Ey, Ez = E_inc(100.0)
    assert Ex.dtype == np.float32 and Ey.dtype == np.float32 and Ez.dtype == np.float32
    assert np.all(np.isfinite(Ex)) and np.all(np.isfinite(Ey)) and np.all(np.isfinite(Ez))

    # Also check FP32 FastDGTDWorkspace matches FP64 within single-precision tolerance
    N = 2
    VX, EToV = _cube_mesh(n=3, size=120.0)
    ref = build_reference_full(N)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt, LIFT = ref['Dr'], ref['Ds'], ref['Dt'], ref['LIFT']
    x_tmp, y_tmp, z_tmp = build_nodes_highorder(VX, EToV, ref)
    _, _, _, pml_el = build_pml_profiles(x_tmp, y_tmp, z_tmp, 60, 60, 60, 30.0)
    cen = VX[EToV].mean(axis=1)
    metal = (~pml_el) & (np.max(np.abs(cen), axis=1) < 20.0)
    _, EToV, metal, _, K_m, K_p = reorder_elements(EToV, metal, pml_el)
    K = len(EToV)
    x, y, z = build_nodes_highorder(VX, EToV, ref)
    rx, ry, rz, sx, sy, sz, tx, ty, tz, _ = geometric_factors(x, y, z, Dr, Ds, Dt)
    nx, ny, nz, _, Fs, _ = normals_surface(x, y, z, Dr, Ds, Dt, ref['fmask'], Nfp)
    vM, vP, _, _ = build_face_connectivity(EToV, x, y, z, ref['fmask'], Nfp)
    mapB = (vM == vP)
    sig_x, sig_y, sig_z, _ = build_pml_profiles(x, y, z, 60, 60, 60, 30.0)
    pmask = np.zeros(K, dtype=bool); pmask[K_p:] = True
    op = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=LIFT,
              rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
              nx=nx, ny=ny, nz=nz, Fscale=Fs, vmapM=vM, vmapP=vP, mapB=mapB,
              K=K, Np=Np, Nfp=Nfp)
    src = dict(xm=x[:K_m], ym=y[:K_m], zm=z[:K_m], v=0.4, x0=0.0, y0=25.0,
               sigma=5.0, q=-1.0, t_center=20.0, ramp_len=10.0, profile="gaussian", erf=erf)

    ws64 = FastDGTDWorkspace(
        op, K_metal=K_m, K_phys=K_p, wp2=0.01, gamma=0.02, bc="silver-muller",
        absorber="pml", pml_coeffs=CFSUPML(sig_x, sig_y, sig_z, pmask, alpha=5e-4, xp=np, dtype=np.float64).coeffs,
        pml_alpha=5e-4, src_params=src, xp=np, dtype=np.float64)
    ws32 = FastDGTDWorkspace(
        op, K_metal=K_m, K_phys=K_p, wp2=0.01, gamma=0.02, bc="silver-muller",
        absorber="pml", pml_coeffs=CFSUPML(sig_x, sig_y, sig_z, pmask, alpha=5e-4, xp=np, dtype=np.float32).coeffs,
        pml_alpha=5e-4, src_params=src, xp=np, dtype=np.float32)

    dt = 0.5
    for step in range(5):
        tsim = step * dt
        for i in range(5):
            for ws in (ws64, ws32):
                ws.compute_rhs(tsim + RK4C[i] * dt)
                ws.rk4_stage_update(RK4A[i], RK4B[i], dt)

    assert ws32.U.dtype == np.float32
    np.testing.assert_allclose(ws32.U, ws64.U, rtol=1e-4, atol=1e-6)


def test_parallel_frame_rendering(tmp_path):
    """Parallel make_frames(workers=2) produces all expected PNGs cleanly."""
    gx = np.linspace(-600.0, 600.0, 40)
    gz = np.linspace(-400.0, 400.0, 30)
    np.savez(tmp_path / "plane_coords.npz", x=gx, z=gz, y=0.0)
    (tmp_path / "run_info.json").write_text(json.dumps(dict(
        t_center_fs=10.0, v=0.4, x0=360.0, R=15.0, L=1200.0,
        half_extent_nm=[1200.0, 600.0, 900.0], pml_nm=300.0,
    )))
    for s in range(4):
        E = np.full((len(gz), len(gx)), 1e-4 * (s + 1), dtype=np.float32)
        np.savez(tmp_path / f"plane_{s:07d}.npz", E=E, t_fs=10.0 + 0.25 * s)

    make_frames(str(tmp_path), workers=2, dpi=60)
    for s in range(4):
        assert (tmp_path / "frames" / f"f_{s:07d}.png").exists()
