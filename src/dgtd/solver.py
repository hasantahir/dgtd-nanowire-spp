"""
solver.py — GPU (CuPy) / CPU (NumPy) high-order nodal DGTD solver for
swift-electron SPP excitation on a silver nanowire.
Zhao et al., Phys. Rev. B 113, 085425 (2026).

Formulation:
  - element-wise Drude materials from the mesh "silver" physical group
  - scattered-field: analytic Gaussian-charge incident field drives the Drude
    ADE inside the metal only (keeps vacuum background at exact zero)
  - upwind flux with vacuum impedances (eps_inf = 1 in both media)
  - 3D CFS-UPML absorbing layer + Silver-Müller outgoing outer boundary
    (legacy isotropic sponge and PEC outer wall retained as CLI options)
  - strict CFL from true minimum insphere (clip_pct = 0 by default)
  - 5-stage 4th-order low-storage Runge-Kutta (Carpenter-Kennedy)

Output (all in --outdir):
  plane_XXXXXXX.npz   |E_ind| on a regular grid in the plane y = PLANE_Y,
                      evaluated from the DG polynomials (omitted with --no-snaps)
  plane_coords.npz    the snapshot grid axes
  eels_line.npz       Ez_ind evaluated along the electron trajectory strictly
                      inside the physical domain (excluding the PML)
  wire_line.npz       |E_ind| evaluated along a line parallel to the wire
  nearfield_probe.npz Ez_ind at r_s = (x0, y0, zs) near the wire surface (Fig. 2i)
  run_info.json       parameters needed by post-processing and scan analysis
"""
import argparse
import json
import os
import sys
import time
import numpy as np

# ---------------------------------------------------------------- GPU backend
try:
    import cupy as xp
    GPU = True
except Exception:
    import numpy as xp
    GPU = False


def to_cpu(a):
    return xp.asnumpy(a) if GPU else np.asarray(a)


from .curved import (
    build_curved_operators,
    build_nodes_tet10,
    detect_curved_tets,
    orient_tet10,
)
from .dg_nodal3d import build_reference_full
from .dg_geom import geometric_factors, normals_surface, orient_tets
from .dg_connect import build_face_connectivity
from .kernels import FastDGTDWorkspace, reorder_elements
from .pml import CFSUPML, build_pml_profiles
from .sampling import PointSampler
from .source import make_incident_field

# ---------------------------------------------------------------- defaults
ORDER           = 3
R_WIRE          = 15.0
L_WIRE          = 1200.0
SRC_V           = 0.4
SRC_B           = 5.0
SRC_X0          = 360.0
SRC_Y0          = R_WIRE + SRC_B          # 20 nm (aloof; 0 for penetrating)
SIGMA_E         = 5.0
Q_AMP           = -1.0                    # electron charge, units of e
SRC_PROFILE     = "gaussian"              # paper's Gaussian charge ("plummer" = old)
T_CENTER_FS     = 15.0                    # matches Movie_DGTD.mp4 (~-14.5 fs start)
RAMP_FS         = 5.0                     # smooth C2 fade-in of the incident field
TOTAL_FS        = 200.0                   # matches paper SI Sec. S7.C (200 fs)
E_UNIT_V_PER_NM = 1.439964547             # e / (4 pi eps0 nm^2) in V/nm
C_CFL           = 4.0                     # RK4(5) safe CFL for r_in/(N+1)^2 (>2x below worst-case PEC limit ~8.6)
PML_NM          = 300.0                   # absorber thickness, matches make_mesh.py
PML_SIGMA_MAX   = 0.09                    # UPML cubic peak conductivity (nm^-1)
PML_ALPHA       = 5e-4                    # CFS shift (nm^-1) to prevent DC drift
SPONGE_SIGMA    = 0.15                    # legacy isotropic sponge peak (nm^-1)
PLANE_Y         = 0.0                     # snapshot plane (contains the wire axis)
PLANE_DH        = 4.0                     # snapshot grid spacing, nm
NEARFIELD_ZS    = 30.0                    # z_s for Fig. 2(i) probe (R < z_s < 2pi c/wp)
REC_EVERY       = 10                      # record line probes every Nth step (~0.005 fs at cfl=4)
FP32            = False                   # True: ~10-20x faster on RTX GPUs

c_phys = 299.792458
hbar   = 6.582119569e-16
fs     = 1e-15
WP2    = (((9.17  / hbar) * fs) / c_phys) ** 2
GAMMA  =  ((0.021 / hbar) * fs) / c_phys

# Exact rational Carpenter-Kennedy 5-stage 4th-order low-storage RK coefficients
RK4A = [
    0.0,
    -567301805773.0 / 1357537059087.0,
    -2404267990393.0 / 2016746695238.0,
    -3550918686646.0 / 2091501179385.0,
    -1275806237668.0 / 842570457699.0,
]
RK4B = [
    1432997174477.0 / 9575080441755.0,
    5161836677717.0 / 13612068292357.0,
    1720146321549.0 / 2090206949498.0,
    3134564353537.0 / 4481467310338.0,
    2277821191437.0 / 14882151754819.0,
]
RK4C = [
    0.0,
    1432997174477.0 / 9575080441755.0,
    2526269341429.0 / 6820363962896.0,
    2006345519317.0 / 3224310063776.0,
    2802321613138.0 / 2924317926251.0,
]


# ---------------------------------------------------------------- mesh input
def read_tets(path, L_wire=L_WIRE, R_wire=R_WIRE):
    """
    Read tetrahedral mesh (um->nm) and element-wise metal mask from 'silver' group.
    Automatically handles both order-2 curved Tet10 (Gmsh type 11, shape (K, 10))
    and order-1 straight Tet4 (Gmsh type 4, shape (K, 4)).
    """
    import gmsh
    gmsh.initialize()
    gmsh.open(path)

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    node_coords = node_coords.reshape(-1, 3) * 1000.0
    tag2idx = {int(t): i for i, t in enumerate(node_tags)}

    etypes, etags_list, enodes = gmsh.model.mesh.getElements(dim=3)
    et_list = [int(t) for t in etypes]
    if 11 in et_list:
        etype, nnod = 11, 10
    elif 4 in et_list:
        etype, nnod = 4, 4
    else:
        gmsh.finalize()
        raise RuntimeError(f"no Tet4 (4) or Tet10 (11) elements found in {path} (got {et_list})")
    ti = et_list.index(etype)
    EToV = np.vectorize(tag2idx.get)(enodes[ti].reshape(-1, nnod)).astype(np.int64)
    tag2row = {int(t): i for i, t in enumerate(etags_list[ti])}

    metal = np.zeros(len(EToV), dtype=bool)
    found = False
    for (dim, ptag) in gmsh.model.getPhysicalGroups(3):
        if gmsh.model.getPhysicalName(dim, ptag) == "silver" or ptag == 1:
            found = True
            for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, ptag):
                et, etg, _ = gmsh.model.mesh.getElements(dim, int(ent))
                for tt, tags in zip(et, etg):
                    if int(tt) == etype:
                        for tg in tags:
                            r = tag2row.get(int(tg))
                            if r is not None:
                                metal[r] = True
    gmsh.finalize()

    if not found:
        print("WARNING: no 'silver' physical group; falling back to centroid test")
        c = node_coords[EToV[:, :4]].mean(axis=1)
        r2 = c[:, 1] ** 2 + c[:, 2] ** 2
        half_cyl = max(0.0, L_wire / 2.0 - R_wire)
        metal = (
            ((np.abs(c[:, 0]) <= half_cyl) & (r2 <= R_wire ** 2))
            | (((c[:, 0] + half_cyl) ** 2 + r2) <= R_wire ** 2)
            | (((c[:, 0] - half_cyl) ** 2 + r2) <= R_wire ** 2)
        )
    return node_coords, EToV, metal


def build_nodes_highorder(VX, EToV, ref):
    r, s, t = ref['r'], ref['s'], ref['t']
    V0 = VX[EToV[:, 0]]; V1 = VX[EToV[:, 1]]
    V2 = VX[EToV[:, 2]]; V3 = VX[EToV[:, 3]]
    a1 = 0.5 * (1 + r)[None, :, None]
    a2 = 0.5 * (1 + s)[None, :, None]
    a3 = 0.5 * (1 + t)[None, :, None]
    X = (V0[:, None, :] + a1 * (V1 - V0)[:, None, :]
                        + a2 * (V2 - V0)[:, None, :]
                        + a3 * (V3 - V0)[:, None, :])
    return X[:, :, 0].copy(), X[:, :, 1].copy(), X[:, :, 2].copy()


# ---------------------------------------------------------------- GPU kernels
def make_rhs(op, phys):
    """Close over device arrays; returns the RHS function for the RK loop."""
    Dr, Ds, Dt, LIFT = op['Dr'], op['Ds'], op['Dt'], op['LIFT']
    DrT, DsT, DtT, LIFTT = Dr.T.copy(), Ds.T.copy(), Dt.T.copy(), LIFT.T.copy()
    rx, ry, rz = op['rx'], op['ry'], op['rz']
    sx, sy, sz = op['sx'], op['sy'], op['sz']
    tx, ty, tz = op['tx'], op['ty'], op['tz']
    nx, ny, nz, Fscale = op['nx'], op['ny'], op['nz'], op['Fscale']
    vmapM, vmapP, mapB = op['vmapM'], op['vmapP'], op['mapB']
    K, Np, Nfp = op['K'], op['Np'], op['Nfp']
    m       = phys['metal_elems']
    wp2     = phys['wp2']
    gam     = phys['gamma']
    bc      = phys.get('bc', 'silver-muller')
    pml     = phys.get('pml', None)
    sigma   = phys.get('sigma', None)
    E_inc   = phys['E_inc']
    xp_mod  = phys.get('xp', xp)

    def curl(ux, uy, uz):
        uxr, uxs, uxt = ux @ DrT, ux @ DsT, ux @ DtT
        uyr, uys, uyt = uy @ DrT, uy @ DsT, uy @ DtT
        uzr, uzs, uzt = uz @ DrT, uz @ DsT, uz @ DtT
        cx = (ry * uzr + sy * uzs + ty * uzt) - (rz * uyr + sz * uys + tz * uyt)
        cy = (rz * uxr + sz * uxs + tz * uxt) - (rx * uzr + sx * uzs + tx * uzt)
        cz = (rx * uyr + sx * uys + tx * uyt) - (ry * uxr + sy * uxs + ty * uxt)
        return cx, cy, cz

    def rhs(Hx, Hy, Hz, Ex, Ey, Ez, Jx, Jy, Jz, t_sim, pml_aux=None):
        cHx, cHy, cHz = curl(Hx, Hy, Hz)
        cEx, cEy, cEz = curl(Ex, Ey, Ez)

        def jump(u):
            uf = u.reshape(-1)
            return (uf[vmapM] - uf[vmapP]).reshape(K, 4 * Nfp)

        dHx, dHy, dHz = jump(Hx), jump(Hy), jump(Hz)
        dEx_, dEy_, dEz_ = jump(Ex), jump(Ey), jump(Ez)

        # Exterior boundary condition:
        #   silver-muller : outgoing wave (E^+ = 0, H^+ = 0 -> [E] = E^-, [H] = H^-)
        #   pec           : perfectly conducting wall ([E] = 2 E^-, [H] = 0)
        ExM = Ex.reshape(-1)[vmapM].reshape(K, 4 * Nfp)
        EyM = Ey.reshape(-1)[vmapM].reshape(K, 4 * Nfp)
        EzM = Ez.reshape(-1)[vmapM].reshape(K, 4 * Nfp)
        if bc == 'silver-muller':
            HxM = Hx.reshape(-1)[vmapM].reshape(K, 4 * Nfp)
            HyM = Hy.reshape(-1)[vmapM].reshape(K, 4 * Nfp)
            HzM = Hz.reshape(-1)[vmapM].reshape(K, 4 * Nfp)
            dEx_ = xp_mod.where(mapB, ExM, dEx_)
            dEy_ = xp_mod.where(mapB, EyM, dEy_)
            dEz_ = xp_mod.where(mapB, EzM, dEz_)
            dHx  = xp_mod.where(mapB, HxM, dHx)
            dHy  = xp_mod.where(mapB, HyM, dHy)
            dHz  = xp_mod.where(mapB, HzM, dHz)
        elif bc == 'pec':
            dEx_ = xp_mod.where(mapB, 2.0 * ExM, dEx_)
            dEy_ = xp_mod.where(mapB, 2.0 * EyM, dEy_)
            dEz_ = xp_mod.where(mapB, 2.0 * EzM, dEz_)
            dHx  = xp_mod.where(mapB, 0.0, dHx)
            dHy  = xp_mod.where(mapB, 0.0, dHy)
            dHz  = xp_mod.where(mapB, 0.0, dHz)
        else:
            raise ValueError(f"unknown outer boundary condition {bc!r}")

        ndH = nx * dHx + ny * dHy + nz * dHz
        ndE = nx * dEx_ + ny * dEy_ + nz * dEz_
        nxEx = ny * dEz_ - nz * dEy_
        nxEy = nz * dEx_ - nx * dEz_
        nxEz = nx * dEy_ - ny * dEx_
        nxHx = ny * dHz - nz * dHy
        nxHy = nz * dHx - nx * dHz
        nxHz = nx * dHy - ny * dHx

        fHx = -nxEx - (dHx - ndH * nx)
        fHy = -nxEy - (dHy - ndH * ny)
        fHz = -nxEz - (dHz - ndH * nz)
        fEx =  nxHx - (dEx_ - ndE * nx)
        fEy =  nxHy - (dEy_ - ndE * ny)
        fEz =  nxHz - (dEz_ - ndE * nz)

        half = 0.5 * Fscale
        dHx_ =  cEx + (half * fHx) @ LIFTT
        dHy_ =  cEy + (half * fHy) @ LIFTT
        dHz_ =  cEz + (half * fHz) @ LIFTT
        dEx  = -cHx + (half * fEx) @ LIFTT
        dEy  = -cHy + (half * fEy) @ LIFTT
        dEz  = -cHz + (half * fEz) @ LIFTT

        # Drude ADE on metal ELEMENTS, driven by the total in-metal field
        dJx = xp_mod.zeros_like(Jx)
        dJy = xp_mod.zeros_like(Jy)
        dJz = xp_mod.zeros_like(Jz)
        if E_inc is not None:
            Eix, Eiy, Eiz = E_inc(t_sim)
            dJx[m] = wp2 * (Ex[m] + Eix) - gam * Jx[m]
            dJy[m] = wp2 * (Ey[m] + Eiy) - gam * Jy[m]
            dJz[m] = wp2 * (Ez[m] + Eiz) - gam * Jz[m]
            dEx[m] -= Jx[m]; dEy[m] -= Jy[m]; dEz[m] -= Jz[m]

        # Absorbing layer: 3D CFS-UPML (default) or legacy isotropic sponge
        d_pml = None
        if pml is not None:
            rhs_6 = [dHx_, dHy_, dHz_, dEx, dEy, dEz]
            d_pml = pml.apply((Hx, Hy, Hz, Ex, Ey, Ez), rhs_6, pml_aux)
            dHx_, dHy_, dHz_, dEx, dEy, dEz = rhs_6
        elif sigma is not None:
            dEx -= sigma * Ex; dEy -= sigma * Ey; dEz -= sigma * Ez
            dHx_ -= sigma * Hx; dHy_ -= sigma * Hy; dHz_ -= sigma * Hz

        out = (dHx_, dHy_, dHz_, dEx, dEy, dEz, dJx, dJy, dJz)
        return (out, d_pml) if pml is not None else out

    return rhs


# ---------------------------------------------------------------- main
def main(mesh_path, total_fs, outdir, snap_every_fs, cfl, clip_pct,
         t_center_fs=T_CENTER_FS, ramp_fs=RAMP_FS, plane_y=PLANE_Y,
         plane_dh=PLANE_DH, profile=SRC_PROFILE,
         x0=SRC_X0, y0=None, b=SRC_B, v=SRC_V, theta_deg=0.0,
         R_wire=R_WIRE, L_wire=L_WIRE, order=ORDER, nodes="warp-blend", fp32=FP32,
         bc="silver-muller", absorber="pml", pml_nm=PML_NM,
         pml_sigma=PML_SIGMA_MAX, pml_alpha=PML_ALPHA,
         zs_nearfield=NEARFIELD_ZS, no_snaps=False):
    os.makedirs(outdir, exist_ok=True)
    if y0 is None:
        y0 = R_wire + b
    if ramp_fs > t_center_fs:
        raise ValueError("the fade-in must finish before closest approach "
                         f"(ramp {ramp_fs} fs > t_center {t_center_fs} fs)")
    DT = xp.float32 if fp32 else xp.float64
    print(f"backend: {'CuPy/GPU' if GPU else 'NumPy/CPU'}; order p={order} ({nodes}); "
          f"dtype={'fp32' if fp32 else 'fp64'}; bc={bc}; absorber={absorber}",
          flush=True)

    ref = build_reference_full(order, nodes=nodes)
    Np, Nfp = ref['Np'], ref['Nfp']
    Dr, Ds, Dt = ref['Dr'], ref['Ds'], ref['Dt']

    VX, EToV_raw, metal = read_tets(mesh_path, L_wire=L_wire, R_wire=R_wire)
    is_tet10 = (EToV_raw.shape[1] == 10)
    if is_tet10:
        EToV_raw, n_flipped = orient_tet10(VX, EToV_raw)
    else:
        EToV_raw, n_flipped = orient_tets(VX, EToV_raw)
    if n_flipped:
        print(f"oriented {n_flipped} negatively-signed tetrahedra (J > 0 enforced)",
              flush=True)

    # ---- Absorbing boundary region (derived from mesh half-extents)
    hx = float(np.abs(VX[:, 0]).max())
    hy = float(np.abs(VX[:, 1]).max())
    hz = float(np.abs(VX[:, 2]).max())

    # Identify PML elements from vertex coordinates and reorder into contiguous
    # [metal | physical vacuum | PML] blocks so Drude ADE and CFS-UPML operate
    # on zero-copy slices with no gather/scatter.
    if absorber == "pml" and pml_nm > 0 and pml_sigma > 0:
        vc = VX[EToV_raw[:, :4]]                        # (K, 4, 3)
        pml_elems_init = np.any(
            (np.abs(vc[:, :, 0]) > hx - pml_nm)
            | (np.abs(vc[:, :, 1]) > hy - pml_nm)
            | (np.abs(vc[:, :, 2]) > hz - pml_nm),
            axis=1,
        )
    else:
        pml_elems_init = np.zeros(len(EToV_raw), dtype=bool)

    _, EToV_raw, metal, _, K_metal, K_phys = reorder_elements(EToV_raw, metal, pml_elems_init)
    EToV = EToV_raw[:, :4]
    EToV10 = EToV_raw if is_tet10 else None
    K = EToV.shape[0]
    K_pml = K - K_phys
    print(f"mesh: {K} {'Tet10' if is_tet10 else 'Tet4'} "
          f"(metal {K_metal}, phys-vac {K_phys - K_metal}, PML {K_pml}), "
          f"Np={Np} -> {K*Np} nodes", flush=True)

    # Build nodal coordinates (quadratic isoparametric on Tet10, affine on Tet4)
    if is_tet10:
        is_curved, curv_dev = detect_curved_tets(VX, EToV10)
        x, y, z = build_nodes_tet10(VX, EToV10, ref)
    else:
        is_curved = np.zeros(K, dtype=bool)
        x, y, z = build_nodes_highorder(VX, EToV, ref)

    rx, ry, rz, sx, sy, sz, tx, ty, tz, J = geometric_factors(x, y, z, Dr, Ds, Dt)
    nx, ny, nz, sJ, Fscale, _ = normals_surface(x, y, z, Dr, Ds, Dt, ref['fmask'], Nfp)
    vmapM, vmapP, EToE, EToF = build_face_connectivity(EToV, x, y, z, ref['fmask'], Nfp)
    mapB = (vmapM == vmapP)

    curved_ops = None
    if is_tet10 and np.any(is_curved):
        t_c0 = time.time()
        curved_idx = np.where(is_curved)[0]
        curved_ops = build_curved_operators(VX, EToV10, curved_idx, ref)
        # Report exact curved vs straight metal volume recovery
        vt_m = VX[EToV[:K_metal]]
        vol_lin_m = np.abs(np.einsum('ij,ij->i', np.cross(vt_m[:, 1] - vt_m[:, 0], vt_m[:, 2] - vt_m[:, 0]),
                                     vt_m[:, 3] - vt_m[:, 0])) / 6.0
        vol_tot_curv = vol_lin_m.copy()
        in_m = curved_idx < K_metal
        vol_tot_curv[curved_idx[in_m]] = curved_ops['vol_curved'][in_m]
        vol_exact = np.pi * (R_wire ** 2) * (L_wire - 2.0 * R_wire) + (4.0 / 3.0) * np.pi * (R_wire ** 3)
        print(f"curved Tet10: {len(curved_idx)} surface tets ({100*len(curved_idx)/K:.1f}%), "
              f"min J_q={curved_ops['J_min']:.3f}, built in {time.time() - t_c0:.1f} s", flush=True)
        print(f"silver volume: straight {100*(vol_lin_m.sum()/vol_exact - 1):+.2f}% -> "
              f"curved {100*(vol_tot_curv.sum()/vol_exact - 1):+.3f}% vs analytic capsule",
              flush=True)

    # CFL from true geometric insphere (clip_pct=0 = strict minimum by default)
    vt = VX[EToV]
    v0, v1, v2, v3 = vt[:, 0], vt[:, 1], vt[:, 2], vt[:, 3]
    vol  = np.abs(np.einsum('ij,ij->i', np.cross(v1 - v0, v2 - v0), v3 - v0)) / 6.0
    ta   = lambda a, b_, c: 0.5 * np.linalg.norm(np.cross(b_ - a, c - a), axis=1)
    Atot = ta(v0, v1, v2) + ta(v0, v1, v3) + ta(v1, v2, v3) + ta(v0, v2, v3)
    r_in = 3.0 * vol / Atot
    if clip_pct > 0:
        h_cfl = float(np.percentile(r_in, clip_pct))
        print(f"WARNING: --clip-pct {clip_pct} ignores the smallest {clip_pct}% of "
              "elements; set --clip-pct 0 for guaranteed explicit RK4 stability",
              flush=True)
    else:
        h_cfl = float(r_in.min())
    dt = cfl * h_cfl / (order + 1) ** 2
    nsteps = int(total_fs * c_phys / dt)
    print(f"r_in min {r_in.min():.3f} / p{clip_pct} {h_cfl:.3f} / median "
          f"{np.median(r_in):.3f} nm", flush=True)
    print(f"dt={dt/c_phys:.3e} fs; steps={nsteps}", flush=True)
    print(f"domain half-extent: x {hx:.0f}, y {hy:.0f}, z {hz:.0f} nm; "
          f"PML {pml_nm:.0f} nm", flush=True)
    print(f"clear vacuum above the wire: {hz - pml_nm - R_wire:.0f} nm "
          f"-> outgoing fronts stay visible for "
          f"{(hz - pml_nm - R_wire) / c_phys:.1f} fs", flush=True)

    pml_coeffs = None
    sponge_sigma = None
    if absorber == "pml":
        sig_x, sig_y, sig_z, pml_elems_node = build_pml_profiles(
            x, y, z, hx, hy, hz, pml_nm, sigma_max=pml_sigma, grade=3)
        if np.any(metal & pml_elems_node):
            raise ValueError("metal elements overlap the PML region; enlarge the physical domain")
        pml_mask_cont = np.zeros(K, dtype=bool)
        pml_mask_cont[K_phys:] = True
        pml_obj = CFSUPML(sig_x, sig_y, sig_z, pml_mask_cont, alpha=pml_alpha,
                          xp=xp, dtype=DT)
        pml_coeffs = pml_obj.coeffs
        print(f"CFS-UPML (contiguous fused): {K_pml} PML tets ({100*K_pml/K:.1f}%), "
              f"sigma_max={pml_sigma} nm^-1, alpha={pml_alpha} nm^-1", flush=True)
    elif absorber == "sponge":
        dxp = np.maximum(0.0, np.abs(x) - (hx - pml_nm)) / pml_nm
        dyp = np.maximum(0.0, np.abs(y) - (hy - pml_nm)) / pml_nm
        dzp = np.maximum(0.0, np.abs(z) - (hz - pml_nm)) / pml_nm
        sponge_sigma = SPONGE_SIGMA * (dxp ** 3 + dyp ** 3 + dzp ** 3)
        print(f"legacy isotropic sponge: sigma_max={SPONGE_SIGMA} nm^-1", flush=True)
    else:
        raise ValueError(f"unknown absorber {absorber!r}")

    if GPU:
        from cupyx.scipy.special import erf as _erf
    else:
        from scipy.special import erf as _erf

    op_np = dict(Dr=Dr, Ds=Ds, Dt=Dt, LIFT=ref['LIFT'],
                 rx=rx, ry=ry, rz=rz, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, tz=tz,
                 nx=nx, ny=ny, nz=nz, Fscale=Fscale,
                 vmapM=vmapM, vmapP=vmapP, mapB=mapB, K=K, Np=Np, Nfp=Nfp)
    src_params = dict(
        xm=x[:K_metal], ym=y[:K_metal], zm=z[:K_metal],
        v=v, x0=x0, y0=y0, sigma=SIGMA_E, q=Q_AMP,
        t_center=t_center_fs * c_phys, ramp_len=ramp_fs * c_phys,
        profile=profile, theta_deg=theta_deg, erf=_erf,
    )
    ws = FastDGTDWorkspace(
        op_np, K_metal=K_metal, K_phys=K_phys, wp2=WP2, gamma=GAMMA,
        bc=bc, absorber=absorber, pml_coeffs=pml_coeffs, pml_alpha=pml_alpha,
        sponge_sigma=sponge_sigma, src_params=src_params,
        curved_ops=curved_ops, xp=xp, dtype=DT,
    )
    z_start = -v * t_center_fs * c_phys
    print(f"source: {profile} charge, v={v}c, x0={x0} nm, y0={y0} nm, "
          f"sigma={SIGMA_E} nm; starts at z={z_start:.0f} nm "
          f"({t_center_fs} fs before closest approach), fade-in {ramp_fs} fs",
          flush=True)
    print(f"engine: {'fused CuPy kernels + batched cuBLAS GEMMs' if GPU else 'batched NumPy BLAS GEMMs'}"
          f"{' + curved Tet10' if curved_ops is not None else ''}", flush=True)

    def sampler(pts):
        s_ = PointSampler(VX, EToV, ref, order, pts, xp=xp, dtype=DT,
                          EToV10=EToV10, is_curved=is_curved)
        if s_.n_missing:
            print(f"  NOTE: {s_.n_missing} of {len(pts)} sample points lie "
                  "outside the mesh and read as 0", flush=True)
        return s_

    # ---- EELS: longitudinal field E_par = v_hat . E_ind along the ELECTRON
    # TRAJECTORY strictly inside the PHYSICAL domain (excluding the PML so
    # absorber damping never contaminates Gamma_EELS). Supports oblique tilt
    # theta_deg in the xz-plane: r_e(s) = (x0 + s sin(theta), y0, s cos(theta)).
    NZ = 1024
    th_rad = np.deg2rad(float(theta_deg))
    sin_th, cos_th = float(np.sin(th_rad)), float(np.cos(th_rad))
    xlim_phys = max(100.0, hx - pml_nm)
    zlim_phys = max(100.0, hz - pml_nm)
    s_lo, s_hi = -1e9, 1e9
    if abs(cos_th) > 1e-9:
        s1, s2 = -zlim_phys / cos_th, zlim_phys / cos_th
        s_lo, s_hi = max(s_lo, min(s1, s2)), min(s_hi, max(s1, s2))
    if abs(sin_th) > 1e-9:
        s1, s2 = (-xlim_phys - x0) / sin_th, (xlim_phys - x0) / sin_th
        s_lo, s_hi = max(s_lo, min(s1, s2)), min(s_hi, max(s1, s2))
    zlim = min(abs(s_lo), abs(s_hi)) if abs(sin_th) < 1e-9 else 0.5 * (s_hi - s_lo)
    z_line = np.linspace(s_lo, s_hi, NZ)
    traj = np.stack([x0 + z_line * sin_th, np.full(NZ, y0), z_line * cos_th], axis=1)
    traj_s = sampler(traj)
    nrec = nsteps // REC_EVERY + 1
    Ez_line = np.zeros((nrec, NZ), dtype=np.float32)

    # ---- WIRE-AXIS probe (Paper Fig. 2f): line parallel to the nanowire
    NXW = 512
    x_line = np.linspace(-0.5 * L_wire - 150.0, 0.5 * L_wire + 150.0, NXW)
    wire_pts = np.stack([x_line, np.full(NXW, R_wire + 5.0), np.zeros(NXW)], axis=1)
    wire_s = sampler(wire_pts)
    Ew_line = np.zeros((nrec, NXW), dtype=np.float32)

    # ---- NEAR-FIELD surface probe (Paper Fig. 2i): r_s = (x0, y0, zs)
    nf_y = y0 if abs(y0) > R_wire else (R_wire + b)
    nf_pt = np.array([[x0, nf_y, zs_nearfield]], dtype=float)
    nf_s = sampler(nf_pt)
    Ez_nf = np.zeros(nrec, dtype=np.float32)

    tarr = np.zeros(nrec)
    print(f"line probes: z in [{-zlim:.0f}, {zlim:.0f}] nm ({NZ} pts), "
          f"every {REC_EVERY} steps -> {nrec} samples", flush=True)

    # ---- snapshot plane (optional)
    plane_s = None
    GX = GZ = None
    if not no_snaps and snap_every_fs > 0:
        gx = np.arange(-hx, hx + 1e-9, plane_dh)
        gz = np.arange(-hz, hz + 1e-9, plane_dh)
        GX, GZ = np.meshgrid(gx, gz)
        plane_pts = np.stack([GX.ravel(), np.full(GX.size, plane_y), GZ.ravel()], 1)
        t_loc = time.time()
        plane_s = sampler(plane_pts)
        print(f"snapshot plane y = {plane_y} nm: {gx.size} x {gz.size} points at "
              f"{plane_dh} nm (located in {time.time()-t_loc:.1f} s)", flush=True)
        np.savez_compressed(os.path.join(outdir, "plane_coords.npz"),
                            x=gx, z=gz, y=plane_y)

    info = dict(t_center_fs=t_center_fs, ramp_fs=ramp_fs, v=v,
                x0=x0, y0=y0, b=y0 - R_wire, theta_deg=float(theta_deg),
                sigma_e=SIGMA_E, profile=profile,
                order=order, nodes=nodes, fp32=bool(fp32),
                mesh_order=2 if is_tet10 else 1,
                n_curved_tets=int(is_curved.sum()),
                R=R_wire, L=L_wire,
                plane_y=plane_y, plane_dh=plane_dh, zs_nearfield=zs_nearfield,
                e_unit_V_per_nm=E_UNIT_V_PER_NM,
                half_extent_nm=[hx, hy, hz], pml_nm=pml_nm,
                bc=bc, absorber=absorber, pml_sigma=pml_sigma, pml_alpha=pml_alpha,
                z_line_lim_nm=zlim, dt_fs=dt / c_phys, total_fs=total_fs,
                mesh=os.path.abspath(mesh_path),
                field_units="e/(4 pi eps0 nm^2); multiply by e_unit_V_per_nm for V/nm")
    with open(os.path.join(outdir, "run_info.json"), "w") as fh:
        json.dump(info, fh, indent=1)

    snap_every = max(1, int(snap_every_fs * c_phys / dt)) if plane_s is not None else 0
    PROBE_BUF = 512
    if GPU:
        Ez_line_buf = xp.empty((PROBE_BUF, NZ), dtype=xp.float32)
        Ew_line_buf = xp.empty((PROBE_BUF, NXW), dtype=xp.float32)
        Ez_nf_buf   = xp.empty(PROBE_BUF, dtype=xp.float32)
        buf_start = 0
        buf_count = 0

        def _flush_probes():
            nonlocal buf_start, buf_count
            if buf_count == 0:
                return
            sl = slice(buf_start, buf_start + buf_count)
            Ez_line[sl] = to_cpu(Ez_line_buf[:buf_count])
            Ew_line[sl] = to_cpu(Ew_line_buf[:buf_count])
            Ez_nf[sl]   = to_cpu(Ez_nf_buf[:buf_count])
            buf_start += buf_count
            buf_count = 0

    nfill = 0
    t_start = time.time()
    t0 = None                                       # started after step 0 (excludes CUDA JIT warmup)
    for step in range(nsteps):
        tsim = step * dt
        for i in range(5):
            ws.compute_rhs(tsim + RK4C[i] * dt)
            ws.rk4_stage_update(RK4A[i], RK4B[i], dt)
        tnew = tsim + dt

        if step % REC_EVERY == 0:
            ir = step // REC_EVERY
            nfill = ir + 1
            tarr[ir] = tnew
            if abs(sin_th) < 1e-12:
                e_par_traj = traj_s(ws.U[5])
            else:
                e_par_traj = DT(sin_th) * traj_s(ws.U[3]) + DT(cos_th) * traj_s(ws.U[5])
            if GPU:
                Ez_line_buf[buf_count] = e_par_traj
                Ew_line_buf[buf_count] = wire_s.magnitude(ws.U[3], ws.U[4], ws.U[5])
                Ez_nf_buf[buf_count]   = nf_s(ws.U[5])[0]
                buf_count += 1
                if buf_count == PROBE_BUF:
                    _flush_probes()
            else:
                Ez_line[ir] = e_par_traj.astype(np.float32)
                Ew_line[ir] = wire_s.magnitude(ws.U[3], ws.U[4], ws.U[5]).astype(np.float32)
                Ez_nf[ir]   = float(nf_s(ws.U[5])[0])

        do_snap = bool(snap_every and step % snap_every == 0)
        do_log = do_snap or (not snap_every and step % max(1, nsteps // 20) == 0)
        if do_snap:
            Emag = plane_s.magnitude(ws.U[3], ws.U[4], ws.U[5]).reshape(GX.shape)
            np.savez_compressed(
                os.path.join(outdir, f"plane_{step:07d}.npz"),
                E=to_cpu(Emag).astype(np.float32), t_fs=tnew / c_phys)
        if do_log:
            mE = float(to_cpu(xp.max(xp.abs(ws.U[5]))))
            if step == 0 or t0 is None:
                print(f"step {step}/{nsteps} t={tnew/c_phys - t_center_fs:+7.3f} fs "
                      f"max|Ez|={mE:.3e} (JIT warmup)", flush=True)
            else:
                el = time.time() - t0
                rate = step / max(el, 1e-9)
                eta = (nsteps - step) / max(rate, 1e-9) / 3600
                print(f"step {step}/{nsteps} t={tnew/c_phys - t_center_fs:+7.3f} fs "
                      f"max|Ez|={mE:.3e} {rate:.1f} step/s ETA {eta:.2f} h",
                      flush=True)
        if step == 0:
            if GPU:
                xp.cuda.Stream.null.synchronize()
            t0 = time.time()

    if GPU:
        _flush_probes()

    np.savez_compressed(os.path.join(outdir, "eels_line.npz"),
                        t=tarr[:nfill], z=z_line, Ez=Ez_line[:nfill],
                        v=v, x0=x0, y0=y0, theta_deg=float(theta_deg),
                        t_center=t_center_fs * c_phys)
    np.savez_compressed(os.path.join(outdir, "wire_line.npz"),
                        t=tarr[:nfill], x=x_line, E=Ew_line[:nfill],
                        x0=x0, t_center=t_center_fs * c_phys)
    np.savez_compressed(os.path.join(outdir, "nearfield_probe.npz"),
                        t=tarr[:nfill], Ez=Ez_nf[:nfill],
                        x0=x0, y0=nf_y, zs=zs_nearfield,
                        t_center=t_center_fs * c_phys)
    print(f"done in {(time.time() - t_start) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh", nargs="?", default="paper_mesh.msh")
    ap.add_argument("--total-fs", type=float, default=TOTAL_FS,
                    help="total simulated time in fs (paper uses 200 fs)")
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--snap-fs", type=float, default=0.25)
    ap.add_argument("--no-snaps", action="store_true",
                    help="skip 2D plane snapshots (useful for multi-x0 EELS scans)")
    ap.add_argument("--cfl", type=float, default=C_CFL)
    ap.add_argument("--clip-pct", type=float, default=0.0,
                    help="ignore this %% of worst sliver elements in the CFL "
                         "(0 = strict minimum, recommended)")
    ap.add_argument("--t-center", type=float, default=T_CENTER_FS,
                    help="fs from start to closest approach (paper Movie_DGTD starts at -14.5 fs)")
    ap.add_argument("--ramp-fs", type=float, default=RAMP_FS,
                    help="fade-in time of the incident field in fs (0 = abrupt)")
    ap.add_argument("--x0", type=float, default=SRC_X0,
                    help="electron trajectory x position in nm (360 for Fig. 2a-c, 600 for Fig. 2f)")
    ap.add_argument("--b", type=float, default=SRC_B,
                    help="impact parameter from wire surface in nm (sets y0 = R + b)")
    ap.add_argument("--y0", type=float, default=None,
                    help="explicit electron trajectory y position in nm (overrides --b; 0 = penetrating)")
    ap.add_argument("--penetrating", action="store_true",
                    help="shortcut for --y0 0 (penetrating trajectory, excites bulk plasmon)")
    ap.add_argument("--v", type=float, default=SRC_V,
                    help="electron velocity in units of c (0.4 in paper Fig. 2-3)")
    ap.add_argument("--theta-deg", type=float, default=0.0,
                    help="oblique incidence angle in degrees in the xz-plane (0 = normal to wire)")
    ap.add_argument("--R", type=float, default=R_WIRE, help="nanowire radius in nm")
    ap.add_argument("--L", type=float, default=L_WIRE, help="nanowire total length in nm")
    ap.add_argument("--order", type=int, default=ORDER, help="DG polynomial order (3 or 4)")
    ap.add_argument("--nodes", choices=["warp-blend", "equispaced"], default="warp-blend",
                    help="reference tetrahedron interpolation nodes (default: warp-blend)")
    ap.add_argument("--fp32", action="store_true", default=FP32,
                    help="use single precision (fast on consumer RTX GPUs)")
    ap.add_argument("--bc", choices=["silver-muller", "pec"], default="silver-muller",
                    help="outer boundary condition (paper uses silver-muller)")
    ap.add_argument("--absorber", choices=["pml", "sponge"], default="pml",
                    help="absorbing boundary layer (paper uses 3D PML)")
    ap.add_argument("--pml-nm", type=float, default=PML_NM)
    ap.add_argument("--pml-sigma", type=float, default=PML_SIGMA_MAX)
    ap.add_argument("--pml-alpha", type=float, default=PML_ALPHA)
    ap.add_argument("--zs", type=float, default=NEARFIELD_ZS,
                    help="z position (nm) of the Fig. 2(i) near-field probe")
    ap.add_argument("--plane-y", type=float, default=PLANE_Y,
                    help="y (nm) of the snapshot plane; 0 contains the wire axis")
    ap.add_argument("--plane-dh", type=float, default=PLANE_DH,
                    help="snapshot grid spacing in nm")
    ap.add_argument("--source", choices=["gaussian", "plummer"],
                    default=SRC_PROFILE, help="electron charge profile")
    a = ap.parse_args()
    y0_val = 0.0 if a.penetrating else a.y0
    main(a.mesh, a.total_fs, a.outdir, a.snap_fs, a.cfl, a.clip_pct,
         t_center_fs=a.t_center, ramp_fs=a.ramp_fs, plane_y=a.plane_y,
         plane_dh=a.plane_dh, profile=a.source,
         x0=a.x0, y0=y0_val, b=a.b, v=a.v, theta_deg=a.theta_deg,
         R_wire=a.R, L_wire=a.L, order=a.order, nodes=a.nodes, fp32=a.fp32,
         bc=a.bc, absorber=a.absorber, pml_nm=a.pml_nm,
         pml_sigma=a.pml_sigma, pml_alpha=a.pml_alpha,
         zs_nearfield=a.zs, no_snaps=a.no_snaps)
