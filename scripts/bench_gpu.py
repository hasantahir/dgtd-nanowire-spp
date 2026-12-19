"""
bench_gpu.py — Quick GPU equivalence check and RK4 throughput benchmark.

1. Verifies CuPy/CUDA curved RawKernels + affine kernels match the NumPy CPU
   reference to machine precision on a synthetic curved Tet10 test patch.
2. Benchmarks 50 full RK4 steps on `paper_mesh.msh` (excluding CUDA JIT warmup)
   and prints exact step/s, ms/stage, and projected wall time for a 200 fs run.

Usage:
    python scripts/bench_gpu.py paper_mesh.msh --fp32
"""
import argparse
import time
import numpy as np

from dgtd import (
    build_curved_operators,
    build_reference_full,
    detect_curved_tets,
    geometric_factors,
    normals_surface,
    orient_tet10,
    orient_tets,
)
from dgtd.curved import TET10_EDGES, build_nodes_tet10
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
    SRC_X0,
    WP2,
    build_nodes_highorder,
    c_phys,
    read_tets,
)


def verify_gpu_matches_cpu(cp, dtype):
    """Verify CUDA curved RawKernels + affine kernels match NumPy CPU reference."""
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                  [0, 0, 1], [1, 1, 1.]], float) * 10.0
    EToV4 = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int64)
    bulge = {
        (1, 2): np.array([1.1, 1.1, 0.0]),
        (1, 3): np.array([1.1, 0.0, 1.1]),
        (2, 3): np.array([0.0, 1.1, 1.1]),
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
                edge_node[key] = len(pts)
                pts.append(0.5 * (P[va] + P[vb]) + bulge.get(key, 0.0))
            EToV10[k, loc] = edge_node[key]
    VX = np.array(pts, dtype=float)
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

    ws_cpu = FastDGTDWorkspace(op, K_metal=0, K_phys=2, wp2=0.0, gamma=0.0,
                               bc="silver-muller", absorber="sponge",
                               curved_ops=c_ops, xp=np, dtype=dtype)
    ws_gpu = FastDGTDWorkspace(op, K_metal=0, K_phys=2, wp2=0.0, gamma=0.0,
                               bc="silver-muller", absorber="sponge",
                               curved_ops=c_ops, xp=cp, dtype=dtype)
    rng = np.random.default_rng(42)
    U0 = rng.standard_normal(ws_cpu.U.shape).astype(dtype)
    ws_cpu.U[:] = U0
    ws_gpu.U[:] = cp.asarray(U0)
    ws_cpu.compute_rhs(0.0)
    ws_gpu.compute_rhs(0.0)
    cp.cuda.Stream.null.synchronize()

    dU_gpu = cp.asnumpy(ws_gpu.dU)
    rel_err = np.linalg.norm(dU_gpu - ws_cpu.dU) / np.linalg.norm(ws_cpu.dU)
    tol = 1e-5 if dtype == np.float32 else 1e-12
    print(f"[verify] GPU vs CPU curved RHS rel_err = {rel_err:.3e} (tol {tol:.0e}) -> "
          f"{'PASS' if rel_err < tol else 'FAIL'}", flush=True)
    if rel_err >= tol:
        raise RuntimeError(f"GPU/CPU mismatch: rel_err={rel_err:.3e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh", nargs="?", default="paper_mesh.msh")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--order", type=int, default=ORDER)
    ap.add_argument("--cfl", type=float, default=C_CFL)
    a = ap.parse_args()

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
        verify_gpu_matches_cpu(cp, dtype)

    ref = build_reference_full(a.order)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt = ref['Dr'], ref['Ds'], ref['Dt']

    VX, EToV_raw, metal = read_tets(a.mesh, L_wire=L_WIRE, R_wire=R_WIRE)
    is_tet10 = (EToV_raw.shape[1] == 10)
    EToV_raw, _ = orient_tet10(VX, EToV_raw) if is_tet10 else orient_tets(VX, EToV_raw)
    hx, hy, hz = [float(np.abs(VX[:, i]).max()) for i in range(3)]
    vc = VX[EToV_raw[:, :4]]
    pml_init = np.any(
        (np.abs(vc[:, :, 0]) > hx - PML_NM)
        | (np.abs(vc[:, :, 1]) > hy - PML_NM)
        | (np.abs(vc[:, :, 2]) > hz - PML_NM),
        axis=1,
    )
    _, EToV_raw, metal, _, K_metal, K_phys = reorder_elements(EToV_raw, metal, pml_init)
    EToV = EToV_raw[:, :4]
    EToV10 = EToV_raw if is_tet10 else None
    K = len(EToV)

    if is_tet10:
        is_curved, _ = detect_curved_tets(VX, EToV10)
        x, y, z = build_nodes_tet10(VX, EToV10, ref)
        curved_ops = build_curved_operators(VX, EToV10, np.where(is_curved)[0], ref)
    else:
        x, y, z = build_nodes_highorder(VX, EToV, ref)
        curved_ops = None

    rx, ry, rz, sx, sy, sz, tx, ty, tz, _ = geometric_factors(x, y, z, Dr, Ds, Dt)
    nx, ny, nz, _, Fs, _ = normals_surface(x, y, z, Dr, Ds, Dt, ref['fmask'], Nfp)
    vM, vP, _, _ = build_face_connectivity(EToV, x, y, z, ref['fmask'], Nfp)
    mapB = (vM == vP)

    sig_x, sig_y, sig_z, _ = build_pml_profiles(x, y, z, hx, hy, hz, PML_NM, PML_SIGMA_MAX)
    pmask = np.zeros(K, dtype=bool); pmask[K_phys:] = True
    pml_coeffs = CFSUPML(sig_x, sig_y, sig_z, pmask, alpha=PML_ALPHA, xp=xp, dtype=dtype).coeffs

    vt = VX[EToV]
    v0, v1, v2, v3 = vt[:, 0], vt[:, 1], vt[:, 2], vt[:, 3]
    vol = np.abs(np.einsum('ij,ij->i', np.cross(v1 - v0, v2 - v0), v3 - v0)) / 6.0
    ta = lambda u, v_, w: 0.5 * np.linalg.norm(np.cross(v_ - u, w - u), axis=1)
    r_in = 3.0 * vol / (ta(v0, v1, v2) + ta(v0, v1, v3) + ta(v1, v2, v3) + ta(v0, v2, v3))
    dt = a.cfl * float(r_in.min()) / (a.order + 1) ** 2
    nsteps_200fs = int(200.0 * c_phys / dt)

    op = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=ref['LIFT'],
              rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
              nx=nx, ny=ny, nz=nz, Fscale=Fs, vmapM=vM, vmapP=vP, mapB=mapB,
              K=K, Np=Np, Nfp=Nfp)
    src = dict(xm=x[:K_metal], ym=y[:K_metal], zm=z[:K_metal],
               v=SRC_V, x0=SRC_X0, y0=R_WIRE + SRC_B, sigma=SIGMA_E, q=Q_AMP,
               t_center=15.0 * c_phys, ramp_len=5.0 * c_phys,
               profile="gaussian", erf=_erf)
    ws = FastDGTDWorkspace(
        op, K_metal=K_metal, K_phys=K_phys, wp2=WP2, gamma=GAMMA,
        bc="silver-muller", absorber="pml", pml_coeffs=pml_coeffs,
        pml_alpha=PML_ALPHA, src_params=src, curved_ops=curved_ops,
        xp=xp, dtype=dtype,
    )

    # Warmup 3 steps (compiles all CUDA kernels)
    for step in range(3):
        for i in range(5):
            ws.compute_rhs((step + RK4C[i]) * dt)
            ws.rk4_stage_update(RK4A[i], RK4B[i], dt)
    if gpu:
        cp.cuda.Stream.null.synchronize()

    t0 = time.perf_counter()
    for step in range(a.steps):
        for i in range(5):
            ws.compute_rhs((step + 3 + RK4C[i]) * dt)
            ws.rk4_stage_update(RK4A[i], RK4B[i], dt)
    if gpu:
        cp.cuda.Stream.null.synchronize()
    el = time.perf_counter() - t0

    rate = a.steps / el
    ms_stage = 1000.0 * el / (a.steps * 5)
    hrs_200fs = nsteps_200fs / rate / 3600.0
    print(f"\n[bench] K={K} (curved={len(curved_ops['curved_idx']) if curved_ops else 0}), "
          f"dtype={'fp32' if a.fp32 else 'fp64'}, affine_geom={ws.affine_geom}, "
          f"idx_dtype={ws.idx_dtype.__name__}", flush=True)
    print(f"[bench] {a.steps} RK4 steps in {el:.2f} s -> {rate:.2f} step/s "
          f"({ms_stage:.2f} ms/stage)", flush=True)
    print(f"[bench] projected 200 fs ({nsteps_200fs} steps): {hrs_200fs:.2f} h / trajectory", flush=True)
    if gpu:
        mem_mb = cp.get_default_memory_pool().used_bytes() / (1024 ** 2)
        print(f"[bench] CuPy VRAM used: {mem_mb:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
