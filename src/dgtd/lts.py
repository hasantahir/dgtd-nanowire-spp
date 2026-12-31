"""
lts.py — Multirate Adams-Bashforth Local Time Stepping (LTS-AB3) for Curved
Dispersive Tet10 + 3D CFS-UPML GPU-DGTD (Algorithm 2).

Follows the 2:1-graded power-of-2 multirate AB3 DGTD framework (Gödel,
Schomann, Warburton & Clemens, IEEE Trans. Antennas Propag., vol. 58, no. 5,
pp. 1665-1673, May 2010), extended here to:
  * Order-2 curved isoparametric Tet10 boundary elements (exact quadrature curl
    and factored face-quadrature surface lift),
  * Dispersive Drude ADE + oblique relativistic Gaussian electron sources,
  * Pole-free 3D CFS-UPML absorbing layers (which sit in the coarsest tiers
    and step 4x-16x less frequently than wire-surface elements!).

Element ordering:
  Elements are sorted by ascending tier l = 0, 1, ..., L-1 with local step
  dt_l = 2^l * dt_0, enforcing the 2:1 neighbor rule |l_k - l_{k'}| <= 1 across
  every shared face. Field tensors use leading-element layout U (K, 6, Np) so
  every active tier prefix [0 : tier_ends[l]] is 100% C-contiguous for
  zero-copy cuBLAS GEMMs and fused GPU kernels.

At every fine sub-step m, tiers 0..l_eval are synchronized at t_m while their
2:1-adjacent coarse halo in tier (l_eval + 1) sits at exactly t_m - 0.5*dt_{c}
and is interpolated to t_m using the exact 3rd-order AB3 continuous-output
polynomial (theta = 1/2 weights: 17/24, -7/24, 2/24).
"""
import numpy as np

from .source import SQRT_PI, ramp_factor

# Exact Adams-Bashforth continuous-output weights for order p in {1, 2, 3}:
#   U(t_n + theta * h) = U(t_n) + h * SUM_{k=0}^{p-1} w_k(theta) * R(t_{n-k})
_AB_WEIGHTS_FULL = {
    1: (1.0, 0.0, 0.0),
    2: (1.5, -0.5, 0.0),
    3: (23.0 / 12.0, -16.0 / 12.0, 5.0 / 12.0),
}
_AB_WEIGHTS_HALF = {
    1: (0.5, 0.0, 0.0),
    2: (5.0 / 8.0, -1.0 / 8.0, 0.0),
    3: (17.0 / 24.0, -7.0 / 24.0, 2.0 / 24.0),
}

_LTS_RAW_KERNELS = {}


def assign_lts_tiers(r_in, EToE, max_tiers=4):
    """
    Assign power-of-2 local time-step tiers l_k in {0, ..., max_tiers - 1}
    from element insphere radii `r_in`, enforcing the strict 2:1 face-neighbor
    grading invariant |l_k - l_{k'}| <= 1 across every face in `EToE`.

    Returns
    -------
    tiers     : (K,) int64 array of tier indices (0 = finest, dt_l = 2^l dt_0)
    work_frac : ratio of element-RHS evaluations per macro-step vs global step
    """
    r_in = np.asarray(r_in, dtype=float)
    EToE = np.asarray(EToE, dtype=np.int64)
    r_min = float(r_in.min())
    max_t = max(1, int(max_tiers))
    tiers = np.minimum(
        np.floor(np.log2(np.maximum(r_in / r_min, 1.0))).astype(np.int64),
        max_t - 1,
    )
    # Iteratively enforce 2:1 grading across all interior faces
    while True:
        nbr = tiers[EToE]
        capped = np.minimum(tiers, nbr.min(axis=1) + 1)
        if np.array_equal(capped, tiers):
            break
        tiers = capped

    n_tiers = int(tiers.max()) + 1
    work_frac = sum(float(np.mean(tiers == l)) / (2 ** l) for l in range(n_tiers))
    return tiers, work_frac


def reorder_elements_lts(EToV, metal, pml_elems, tiers):
    """
    Permute elements by ascending LTS tier so every active prefix
    [0 : tier_ends[l]] is contiguous in memory. Within each tier, elements are
    ordered [metal | phys_vac | pml].

    Returns (perm, EToV_ord, metal_ord, pml_ord, tiers_ord, tier_starts, tier_ends).
    """
    metal = np.asarray(metal, dtype=bool)
    pml_elems = np.asarray(pml_elems, dtype=bool)
    tiers = np.asarray(tiers, dtype=np.int64)
    if np.any(metal & pml_elems):
        raise ValueError("metal elements overlap the PML region")

    n_tiers = int(tiers.max()) + 1
    chunks = []
    tier_starts = np.zeros(n_tiers, dtype=np.int64)
    tier_ends = np.zeros(n_tiers, dtype=np.int64)
    pos = 0
    for l in range(n_tiers):
        tier_starts[l] = pos
        in_l = (tiers == l)
        idx_m = np.where(in_l & metal)[0]
        idx_v = np.where(in_l & ~metal & ~pml_elems)[0]
        idx_p = np.where(in_l & pml_elems)[0]
        chunk = np.concatenate([idx_m, idx_v, idx_p])
        chunks.append(chunk)
        pos += len(chunk)
        tier_ends[l] = pos
    perm = np.concatenate(chunks)
    return (
        perm,
        EToV[perm],
        metal[perm],
        pml_elems[perm],
        tiers[perm],
        tier_starts,
        tier_ends,
    )


def _get_lts_raw_kernels(cp, dtype, idx_dtype):
    """Compile and cache element-leading (K, 6, Np) CUDA RawKernels for LTS."""
    t_c = "float" if np.dtype(dtype) == np.float32 else "double"
    i_c = "int" if np.dtype(idx_dtype) == np.int32 else "long long"
    key = (t_c, i_c)
    if key in _LTS_RAW_KERNELS:
        return _LTS_RAW_KERNELS[key]

    src = f"""
    extern "C" __global__
    void dgtd_lts_flux_affine(
        const {t_c}* __restrict__ U,
        const {i_c}* __restrict__ vM_arr,
        const {i_c}* __restrict__ vP_arr,
        const bool*  __restrict__ isB_arr,
        const {t_c}* __restrict__ nx_f,
        const {t_c}* __restrict__ ny_f,
        const {t_c}* __restrict__ nz_f,
        const {t_c}* __restrict__ hf_f,
        {t_c}* __restrict__ flux_buf,
        const long long K_act,
        const int Np,
        const int Nfp,
        const int bc_mode
    ) {{
        int nfp4 = 4 * Nfp;
        long long total = K_act * nfp4;
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;

        long long k = idx / nfp4;
        int fn = (int)(idx - k * nfp4);
        long long fid = idx / Nfp;
        {t_c} nx = nx_f[fid], ny = ny_f[fid], nz = nz_f[fid], hf = hf_f[fid];

        long long vM = (long long)vM_arr[idx];
        long long vP = (long long)vP_arr[idx];
        bool isB = isB_arr[idx];

        // U has shape (K, 6, Np): node index v = e * Np + n -> U[e, c, n]
        long long eM = vM / Np; int nM = (int)(vM - eM * Np);
        long long bM = eM * (6 * Np) + nM;
        {t_c} HxM = U[bM + 0 * Np], HyM = U[bM + 1 * Np], HzM = U[bM + 2 * Np];
        {t_c} ExM = U[bM + 3 * Np], EyM = U[bM + 4 * Np], EzM = U[bM + 5 * Np];

        {t_c} dHx, dHy, dHz, dEx, dEy, dEz;
        if (isB) {{
            if (bc_mode == 0) {{
                dHx = HxM; dHy = HyM; dHz = HzM;
                dEx = ExM; dEy = EyM; dEz = EzM;
            }} else {{
                dHx = ({t_c})0; dHy = ({t_c})0; dHz = ({t_c})0;
                dEx = ({t_c})2 * ExM; dEy = ({t_c})2 * EyM; dEz = ({t_c})2 * EzM;
            }}
        }} else {{
            long long eP = vP / Np; int nP = (int)(vP - eP * Np);
            long long bP = eP * (6 * Np) + nP;
            dHx = HxM - U[bP + 0 * Np]; dHy = HyM - U[bP + 1 * Np]; dHz = HzM - U[bP + 2 * Np];
            dEx = ExM - U[bP + 3 * Np]; dEy = EyM - U[bP + 4 * Np]; dEz = EzM - U[bP + 5 * Np];
        }}

        {t_c} ndH = nx * dHx + ny * dHy + nz * dHz;
        {t_c} ndE = nx * dEx + ny * dEy + nz * dEz;
        {t_c} nxEx = ny * dEz - nz * dEy;
        {t_c} nxEy = nz * dEx - nx * dEz;
        {t_c} nxEz = nx * dEy - ny * dEx;
        {t_c} nxHx = ny * dHz - nz * dHy;
        {t_c} nxHy = nz * dHx - nx * dHz;
        {t_c} nxHz = nx * dHy - ny * dHx;

        // flux_buf has shape (K, 6, 4*Nfp)
        long long fbase = k * (6 * nfp4) + fn;
        flux_buf[fbase + 0 * nfp4] = hf * (-nxEx - (dHx - ndH * nx));
        flux_buf[fbase + 1 * nfp4] = hf * (-nxEy - (dHy - ndH * ny));
        flux_buf[fbase + 2 * nfp4] = hf * (-nxEz - (dHz - ndH * nz));
        flux_buf[fbase + 3 * nfp4] = hf * ( nxHx - (dEx - ndE * nx));
        flux_buf[fbase + 4 * nfp4] = hf * ( nxHy - (dEy - ndE * ny));
        flux_buf[fbase + 5 * nfp4] = hf * ( nxHz - (dEz - ndE * nz));
    }}

    extern "C" __global__
    void dgtd_lts_curl_affine(
        const {t_c}* __restrict__ dU_rst,
        const {t_c}* __restrict__ rx_e,
        const {t_c}* __restrict__ ry_e,
        const {t_c}* __restrict__ rz_e,
        const {t_c}* __restrict__ sx_e,
        const {t_c}* __restrict__ sy_e,
        const {t_c}* __restrict__ sz_e,
        const {t_c}* __restrict__ tx_e,
        const {t_c}* __restrict__ ty_e,
        const {t_c}* __restrict__ tz_e,
        const {t_c}* __restrict__ lift_buf,
        {t_c}* __restrict__ dU,
        const long long K_act,
        const int Np
    ) {{
        long long total = K_act * Np;
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;

        long long k = idx / Np;
        int n = (int)(idx - k * Np);
        {t_c} rx = rx_e[k], ry = ry_e[k], rz = rz_e[k];
        {t_c} sx = sx_e[k], sy = sy_e[k], sz = sz_e[k];
        {t_c} tx = tx_e[k], ty = ty_e[k], tz = tz_e[k];

        // dU_rst has shape (K, 6, 3*Np)
        int np3 = 3 * Np;
        long long rbase = k * (6 * np3) + n;
        {t_c} Hxr = dU_rst[rbase + 0 * np3],        Hxs = dU_rst[rbase + 0 * np3 + Np], Hxt = dU_rst[rbase + 0 * np3 + 2 * Np];
        {t_c} Hyr = dU_rst[rbase + 1 * np3],        Hys = dU_rst[rbase + 1 * np3 + Np], Hyt = dU_rst[rbase + 1 * np3 + 2 * Np];
        {t_c} Hzr = dU_rst[rbase + 2 * np3],        Hzs = dU_rst[rbase + 2 * np3 + Np], Hzt = dU_rst[rbase + 2 * np3 + 2 * Np];
        {t_c} Exr = dU_rst[rbase + 3 * np3],        Exs = dU_rst[rbase + 3 * np3 + Np], Ext = dU_rst[rbase + 3 * np3 + 2 * Np];
        {t_c} Eyr = dU_rst[rbase + 4 * np3],        Eys = dU_rst[rbase + 4 * np3 + Np], Eyt = dU_rst[rbase + 4 * np3 + 2 * Np];
        {t_c} Ezr = dU_rst[rbase + 5 * np3],        Ezs = dU_rst[rbase + 5 * np3 + Np], Ezt = dU_rst[rbase + 5 * np3 + 2 * Np];

        {t_c} cHx = (ry * Hzr + sy * Hzs + ty * Hzt) - (rz * Hyr + sz * Hys + tz * Hyt);
        {t_c} cHy = (rz * Hxr + sz * Hxs + tz * Hxt) - (rx * Hzr + sx * Hzs + tx * Hzt);
        {t_c} cHz = (rx * Hyr + sx * Hys + tx * Hyt) - (ry * Hxr + sy * Hxs + ty * Hxt);
        {t_c} cEx = (ry * Ezr + sy * Ezs + ty * Ezt) - (rz * Eyr + sz * Eys + tz * Eyt);
        {t_c} cEy = (rz * Exr + sz * Exs + tz * Ext) - (rx * Ezr + sx * Ezs + tx * Ezt);
        {t_c} cEz = (rx * Eyr + sx * Eys + tx * Eyt) - (ry * Exr + sy * Exs + ty * Ext);

        long long ubase = k * (6 * Np) + n;
        dU[ubase + 0 * Np] =  cEx + lift_buf[ubase + 0 * Np];
        dU[ubase + 1 * Np] =  cEy + lift_buf[ubase + 1 * Np];
        dU[ubase + 2 * Np] =  cEz + lift_buf[ubase + 2 * Np];
        dU[ubase + 3 * Np] = -cHx + lift_buf[ubase + 3 * Np];
        dU[ubase + 4 * Np] = -cHy + lift_buf[ubase + 4 * Np];
        dU[ubase + 5 * Np] = -cHz + lift_buf[ubase + 5 * Np];
    }}

    extern "C" __global__
    void dgtd_lts_curved_jump(
        const {t_c}* __restrict__ U,
        const {i_c}* __restrict__ vM_c,
        const {i_c}* __restrict__ vP_c,
        const bool*  __restrict__ isB_c,
        {t_c}* __restrict__ dUn_c,
        const long long K_c_act,
        const int Np,
        const int Nfp,
        const int bc_mode
    ) {{
        int nfp4 = 4 * Nfp;
        long long total = K_c_act * nfp4;
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;

        long long kc = idx / nfp4;
        int fn = (int)(idx - kc * nfp4);
        long long vM = (long long)vM_c[idx];
        long long vP = (long long)vP_c[idx];
        bool isB = isB_c[idx];

        long long eM = vM / Np; int nM = (int)(vM - eM * Np);
        long long bM = eM * (6 * Np) + nM;
        long long eP = vP / Np; int nP = (int)(vP - eP * Np);
        long long bP = eP * (6 * Np) + nP;
        long long dst = kc * (6 * nfp4) + fn;

        for (int c = 0; c < 6; ++c) {{
            {t_c} uM = U[bM + c * Np];
            {t_c} du;
            if (isB) {{
                if (bc_mode == 0) du = uM;
                else du = (c < 3) ? ({t_c})0 : (({t_c})2 * uM);
            }} else {{
                du = uM - U[bP + c * Np];
            }}
            dUn_c[dst + c * nfp4] = du;
        }}
    }}

    extern "C" __global__
    void dgtd_lts_curved_flux(
        const {t_c}* __restrict__ dUq_c,
        const {t_c}* __restrict__ nx_q,
        const {t_c}* __restrict__ ny_q,
        const {t_c}* __restrict__ nz_q,
        const {t_c}* __restrict__ wsJ_q,
        {t_c}* __restrict__ fq_c,
        const long long K_c_act,
        const int nqf4
    ) {{
        long long total = K_c_act * nqf4;
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;

        long long kc = idx / nqf4;
        int q = (int)(idx - kc * nqf4);
        {t_c} nx = nx_q[idx], ny = ny_q[idx], nz = nz_q[idx], wsJ = wsJ_q[idx];

        long long base = kc * (6 * nqf4) + q;
        {t_c} dHx = dUq_c[base + 0 * nqf4];
        {t_c} dHy = dUq_c[base + 1 * nqf4];
        {t_c} dHz = dUq_c[base + 2 * nqf4];
        {t_c} dEx = dUq_c[base + 3 * nqf4];
        {t_c} dEy = dUq_c[base + 4 * nqf4];
        {t_c} dEz = dUq_c[base + 5 * nqf4];

        {t_c} ndH = nx * dHx + ny * dHy + nz * dHz;
        {t_c} ndE = nx * dEx + ny * dEy + nz * dEz;
        {t_c} nxEx = ny * dEz - nz * dEy;
        {t_c} nxEy = nz * dEx - nx * dEz;
        {t_c} nxEz = nx * dEy - ny * dEx;
        {t_c} nxHx = ny * dHz - nz * dHy;
        {t_c} nxHy = nz * dHx - nx * dHz;
        {t_c} nxHz = nx * dHy - ny * dHx;

        fq_c[base + 0 * nqf4] = wsJ * (-nxEx - (dHx - ndH * nx));
        fq_c[base + 1 * nqf4] = wsJ * (-nxEy - (dHy - ndH * ny));
        fq_c[base + 2 * nqf4] = wsJ * (-nxEz - (dHz - ndH * nz));
        fq_c[base + 3 * nqf4] = wsJ * ( nxHx - (dEx - ndE * nx));
        fq_c[base + 4 * nqf4] = wsJ * ( nxHy - (dEy - ndE * ny));
        fq_c[base + 5 * nqf4] = wsJ * ( nxHz - (dEz - ndE * nz));
    }}

    extern "C" __global__
    void dgtd_lts_curved_gather(
        const {t_c}* __restrict__ U,
        const {t_c}* __restrict__ rlift,
        const {i_c}* __restrict__ c_idx,
        {t_c}* __restrict__ Uc_T,
        {t_c}* __restrict__ Rc_T,
        const long long K_c_act,
        const int Np
    ) {{
        long long kc = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (kc >= K_c_act) return;
        int j = (int)blockIdx.y;
        long long e = (long long)c_idx[kc];
        long long ubase = e * (6 * Np) + j;
        long long rbase = kc * (6 * Np) + j;
        long long sNK = (long long)Np * K_c_act;
        long long dst = (long long)j * K_c_act + kc;
        for (int c = 0; c < 6; ++c) {{
            Uc_T[c * sNK + dst] = U[ubase + c * Np];
            Rc_T[c * sNK + dst] = rlift[rbase + c * Np];
        }}
    }}

    extern "C" __global__
    void dgtd_lts_curved_vol_lift(
        const {t_c}* __restrict__ Dx_T,
        const {t_c}* __restrict__ Dy_T,
        const {t_c}* __restrict__ Dz_T,
        const {t_c}* __restrict__ Minv_T,
        const {t_c}* __restrict__ Uc_T,
        const {t_c}* __restrict__ Rc_T,
        const {i_c}* __restrict__ c_idx,
        {t_c}* __restrict__ dU,
        const long long K_c_tot,
        const long long K_c_act,
        const int Np
    ) {{
        long long kc = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (kc >= K_c_act) return;
        int i = (int)blockIdx.y;
        long long e = (long long)c_idx[kc];
        long long ubase = e * (6 * Np);
        long long sNK = (long long)Np * K_c_act;
        long long row_base = (long long)i * Np * K_c_tot + kc;

        {t_c} a0 = ({t_c})0, a1 = ({t_c})0, a2 = ({t_c})0;
        {t_c} a3 = ({t_c})0, a4 = ({t_c})0, a5 = ({t_c})0;

        for (int j = 0; j < Np; ++j) {{
            long long m_off = row_base + (long long)j * K_c_tot;
            {t_c} dx = Dx_T[m_off];
            {t_c} dy = Dy_T[m_off];
            {t_c} dz = Dz_T[m_off];
            {t_c} mi = Minv_T[m_off];

            long long u_off = (long long)j * K_c_act + kc;
            {t_c} Hx = Uc_T[0 * sNK + u_off];
            {t_c} Hy = Uc_T[1 * sNK + u_off];
            {t_c} Hz = Uc_T[2 * sNK + u_off];
            {t_c} Ex = Uc_T[3 * sNK + u_off];
            {t_c} Ey = Uc_T[4 * sNK + u_off];
            {t_c} Ez = Uc_T[5 * sNK + u_off];

            a0 += (dy * Ez - dz * Ey) + mi * Rc_T[0 * sNK + u_off];
            a1 += (dz * Ex - dx * Ez) + mi * Rc_T[1 * sNK + u_off];
            a2 += (dx * Ey - dy * Ex) + mi * Rc_T[2 * sNK + u_off];
            a3 += (dz * Hy - dy * Hz) + mi * Rc_T[3 * sNK + u_off];
            a4 += (dx * Hz - dz * Hx) + mi * Rc_T[4 * sNK + u_off];
            a5 += (dy * Hx - dx * Hy) + mi * Rc_T[5 * sNK + u_off];
        }}

        dU[ubase + 0 * Np + i] = a0;
        dU[ubase + 1 * Np + i] = a1;
        dU[ubase + 2 * Np + i] = a2;
        dU[ubase + 3 * Np + i] = a3;
        dU[ubase + 4 * Np + i] = a4;
        dU[ubase + 5 * Np + i] = a5;
    }}

    extern "C" __global__
    void dgtd_lts_drude_source(
        const {t_c}* __restrict__ s_perp_a,
        const {t_c}* __restrict__ dy_a,
        const {t_c}* __restrict__ s_par0_a,
        const {t_c}* __restrict__ rho2_a,
        const {i_c}* __restrict__ m_idx,
        const {t_c}* __restrict__ U,
        const {t_c}* __restrict__ J,
        {t_c}* __restrict__ dU,
        {t_c}* __restrict__ dJ,
        const {t_c} s_e,
        const {t_c} sin_th,
        const {t_c} cos_th,
        const {t_c} g_val,
        const {t_c} inv_sig,
        const {t_c} sig2,
        const {t_c} qg_ramp,
        const {t_c} c_small,
        const {t_c} eps_r3,
        const {t_c} wp2,
        const {t_c} gam,
        const int is_gaussian,
        const long long K_m_act,
        const int Np
    ) {{
        long long total = K_m_act * Np;
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;

        long long km = idx / Np;
        int n = (int)(idx - km * Np);
        long long e = (long long)m_idx[km];

        {t_c} s_perp = s_perp_a[idx];
        {t_c} dy     = dy_a[idx];
        {t_c} s_par  = s_par0_a[idx] - s_e;
        {t_c} rho2   = rho2_a[idx];
        {t_c} gs     = g_val * s_par;

        {t_c} coef;
        if (is_gaussian) {{
            {t_c} r2 = rho2 + gs * gs;
            {t_c} r = sqrt(r2);
            {t_c} u = r * inv_sig;
            if (u < ({t_c})1e-3) {{
                coef = c_small;
            }} else {{
                {t_c} f = erf(u) - ({t_c})1.1283791670955125739 * u * exp(-u * u);
                {t_c} r3 = r2 * r;
                coef = f / (r3 > eps_r3 ? r3 : eps_r3);
            }}
        }} else {{
            {t_c} s = rho2 + gs * gs + sig2;
            coef = ({t_c})1 / (s * sqrt(s));
        }}
        {t_c} a = qg_ramp * coef;
        {t_c} dx = s_perp * cos_th + s_par * sin_th;
        {t_c} dz = -s_perp * sin_th + s_par * cos_th;

        long long ubase = e * (6 * Np) + n;
        long long jbase = km * (3 * Np) + n;
        {t_c} Jx = J[jbase + 0 * Np], Jy = J[jbase + 1 * Np], Jz = J[jbase + 2 * Np];
        dJ[jbase + 0 * Np] = wp2 * (U[ubase + 3 * Np] + a * dx) - gam * Jx;
        dJ[jbase + 1 * Np] = wp2 * (U[ubase + 4 * Np] + a * dy) - gam * Jy;
        dJ[jbase + 2 * Np] = wp2 * (U[ubase + 5 * Np] + a * dz) - gam * Jz;
        dU[ubase + 3 * Np] -= Jx;
        dU[ubase + 4 * Np] -= Jy;
        dU[ubase + 5 * Np] -= Jz;
    }}

    extern "C" __global__
    void dgtd_lts_pml_axis(
        const {t_c}* __restrict__ s1_a,
        const {t_c}* __restrict__ a_s1_a,
        const {t_c}* __restrict__ c_u_a,
        const {t_c}* __restrict__ c_phi_a,
        const {t_c}* __restrict__ c_psi_a,
        const {t_c}* __restrict__ c_chi_a,
        const {i_c}* __restrict__ p_idx,
        const {t_c}* __restrict__ U,
        const {t_c}* __restrict__ P,
        {t_c}* __restrict__ dU,
        {t_c}* __restrict__ dP,
        const {t_c} alpha,
        const int ax,
        const long long K_p_act,
        const int Np
    ) {{
        long long total = K_p_act * Np;
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;

        long long kp = idx / Np;
        int n = (int)(idx - kp * Np);
        long long e = (long long)p_idx[kp];

        {t_c} s1 = s1_a[idx], a_s1 = a_s1_a[idx], c_u = c_u_a[idx];
        {t_c} c_phi = c_phi_a[idx], c_psi = c_psi_a[idx], c_chi = c_chi_a[idx];

        long long ubase = e * (6 * Np) + n;
        long long pbase = kp * (18 * Np) + n;
        int cH = ax, cE = ax + 3;

        {t_c} uH = U[ubase + cH * Np];
        {t_c} phiH = P[pbase + (3 * cH) * Np];
        {t_c} psiH = P[pbase + (3 * cH + 1) * Np];
        {t_c} chiH = P[pbase + (3 * cH + 2) * Np];
        {t_c} wH = uH - phiH;
        dP[pbase + (3 * cH) * Np]     = s1 * uH - a_s1 * phiH;
        dP[pbase + (3 * cH + 1) * Np] = wH - alpha * psiH;
        dP[pbase + (3 * cH + 2) * Np] = psiH - alpha * chiH;
        dU[ubase + cH * Np] -= (c_u * uH + c_phi * phiH + c_psi * psiH - c_chi * chiH);

        {t_c} uE = U[ubase + cE * Np];
        {t_c} phiE = P[pbase + (3 * cE) * Np];
        {t_c} psiE = P[pbase + (3 * cE + 1) * Np];
        {t_c} chiE = P[pbase + (3 * cE + 2) * Np];
        {t_c} wE = uE - phiE;
        dP[pbase + (3 * cE) * Np]     = s1 * uE - a_s1 * phiE;
        dP[pbase + (3 * cE + 1) * Np] = wE - alpha * psiE;
        dP[pbase + (3 * cE + 2) * Np] = psiE - alpha * chiE;
        dU[ubase + cE * Np] -= (c_u * uE + c_phi * phiE + c_psi * psiE - c_chi * chiE);
    }}

    extern "C" __global__
    void dgtd_lts_ab3_advance(
        {t_c}* __restrict__ U,
        const {t_c}* __restrict__ R0,
        const {t_c}* __restrict__ R1,
        const {t_c}* __restrict__ R2,
        const {t_c} w0,
        const {t_c} w1,
        const {t_c} w2,
        const long long n_vals
    ) {{
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= n_vals) return;
        U[idx] += w0 * R0[idx] + w1 * R1[idx] + w2 * R2[idx];
    }}

    extern "C" __global__
    void dgtd_lts_halo_interp(
        {t_c}* __restrict__ U,
        {t_c}* __restrict__ U_saved,
        const {t_c}* __restrict__ R0,
        const {t_c}* __restrict__ R1,
        const {t_c}* __restrict__ R2,
        const {i_c}* __restrict__ h_idx,
        const {t_c} w0,
        const {t_c} w1,
        const {t_c} w2,
        const long long n_halo,
        const int stride_e
    ) {{
        long long total = n_halo * stride_e;
        long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= total) return;
        long long h = i / stride_e;
        int off = (int)(i - h * stride_e);
        long long u_off = (long long)h_idx[h] * stride_e + off;
        {t_c} u0 = U[u_off];
        U_saved[i] = u0;
        U[u_off] = u0 + w0 * R0[u_off] + w1 * R1[u_off] + w2 * R2[u_off];
    }}

    extern "C" __global__
    void dgtd_lts_halo_restore(
        {t_c}* __restrict__ U,
        const {t_c}* __restrict__ U_saved,
        const {i_c}* __restrict__ h_idx,
        const long long n_halo,
        const int stride_e
    ) {{
        long long total = n_halo * stride_e;
        long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= total) return;
        long long h = i / stride_e;
        int off = (int)(i - h * stride_e);
        long long u_off = (long long)h_idx[h] * stride_e + off;
        U[u_off] = U_saved[i];
    }}
    """

    names = [
        "dgtd_lts_flux_affine",
        "dgtd_lts_curl_affine",
        "dgtd_lts_curved_jump",
        "dgtd_lts_curved_flux",
        "dgtd_lts_curved_gather",
        "dgtd_lts_curved_vol_lift",
        "dgtd_lts_drude_source",
        "dgtd_lts_pml_axis",
        "dgtd_lts_ab3_advance",
        "dgtd_lts_halo_interp",
        "dgtd_lts_halo_restore",
    ]
    out = {name: cp.RawKernel(src, name) for name in names}
    _LTS_RAW_KERNELS[key] = out
    return out


class LTSDGTDWorkspace:
    """
    2:1-graded Multirate Adams-Bashforth (LTS-AB3) DGTD workspace supporting
    straight + curved Tet10 elements, Drude ADE with oblique electron sources,
    and 3D CFS-UPML absorbing layers on both GPU (CuPy) and CPU (NumPy).

    Elements MUST be ordered via `reorder_elements_lts(...)`.
    """

    def __init__(self, op, *, tiers, tier_starts, tier_ends, EToE,
                 metal_mask, pml_mask, wp2, gamma,
                 bc="silver-muller", absorber="pml",
                 pml_coeffs=None, pml_alpha=5e-4,
                 src_params=None, curved_ops=None,
                 xp=np, dtype=np.float64):
        self.xp = xp
        self.dtype = dtype
        self.is_cupy = (xp.__name__ == "cupy")
        self.K = int(op['K'])
        self.Np = int(op['Np'])
        self.Nfp = int(op['Nfp'])
        self.bc = bc
        self.bc_mode = np.int32(0 if bc == "silver-muller" else 1)
        self.absorber = absorber

        self.tiers = np.asarray(tiers, dtype=np.int64)
        self.tier_starts = np.asarray(tier_starts, dtype=np.int64)
        self.tier_ends = np.asarray(tier_ends, dtype=np.int64)
        self.n_tiers = len(self.tier_starts)
        self.substeps_per_macro = 1 << (self.n_tiers - 1)
        self.tier_step = np.zeros(self.n_tiers, dtype=np.int64)

        def dev(a):
            a = xp.asarray(a)
            return a.astype(dtype) if a.dtype.kind == 'f' else a

        DrT = np.asarray(op['Dr']).T
        DsT = np.asarray(op['Ds']).T
        DtT = np.asarray(op['Dt']).T
        self.D_all = dev(np.ascontiguousarray(np.hstack([DrT, DsT, DtT])))
        self.LIFTT = dev(np.ascontiguousarray(np.asarray(op['LIFT']).T))

        idx_dtype = xp.int32 if (self.K * self.Np < (1 << 31) - 1) else xp.int64
        self.idx_dtype = idx_dtype

        self.rx = dev(np.ascontiguousarray(np.asarray(op['rx'])[:, 0]))
        self.ry = dev(np.ascontiguousarray(np.asarray(op['ry'])[:, 0]))
        self.rz = dev(np.ascontiguousarray(np.asarray(op['rz'])[:, 0]))
        self.sx = dev(np.ascontiguousarray(np.asarray(op['sx'])[:, 0]))
        self.sy = dev(np.ascontiguousarray(np.asarray(op['sy'])[:, 0]))
        self.sz = dev(np.ascontiguousarray(np.asarray(op['sz'])[:, 0]))
        self.tx = dev(np.ascontiguousarray(np.asarray(op['tx'])[:, 0]))
        self.ty = dev(np.ascontiguousarray(np.asarray(op['ty'])[:, 0]))
        self.tz = dev(np.ascontiguousarray(np.asarray(op['tz'])[:, 0]))
        self.nx = dev(np.ascontiguousarray(np.asarray(op['nx']).reshape(self.K, 4, self.Nfp)[:, :, 0]))
        self.ny = dev(np.ascontiguousarray(np.asarray(op['ny']).reshape(self.K, 4, self.Nfp)[:, :, 0]))
        self.nz = dev(np.ascontiguousarray(np.asarray(op['nz']).reshape(self.K, 4, self.Nfp)[:, :, 0]))
        self.half_Fscale = dev(np.ascontiguousarray(
            0.5 * np.asarray(op['Fscale']).reshape(self.K, 4, self.Nfp)[:, :, 0]
        ))
        self.vmapM = xp.asarray(np.asarray(op['vmapM']).ravel(), dtype=idx_dtype)
        self.vmapP = xp.asarray(np.asarray(op['vmapP']).ravel(), dtype=idx_dtype)
        self.mapB  = xp.asarray(np.asarray(op['mapB']).reshape(self.K, 4 * self.Nfp), dtype=xp.bool_)

        # Precompute 2:1 coarse halo elements for each tier l < n_tiers - 1:
        # elements in tier (l + 1) sharing a face with any element in tiers 0..l.
        EToE = np.asarray(EToE, dtype=np.int64)
        self.halo_idx = []
        self.halo_saved = []
        for l in range(self.n_tiers - 1):
            nbrs = EToE[:self.tier_ends[l]].ravel()
            h_el = np.unique(nbrs[self.tiers[nbrs] == l + 1])
            self.halo_idx.append(xp.asarray(h_el, dtype=idx_dtype))
            self.halo_saved.append(xp.empty((len(h_el), 6, self.Np), dtype=dtype))

        # Element-leading state & 3-slot ring-buffer AB3 RHS history: (3, K, 6, Np)
        # Per-tier ring pointer eliminates full-array R2=R1; R1=R0 copies (3x less traffic).
        self.U = xp.zeros((self.K, 6, self.Np), dtype=dtype)
        self.R_ring = [xp.zeros((self.K, 6, self.Np), dtype=dtype) for _ in range(3)]
        self.dU = xp.zeros((self.K, 6, self.Np), dtype=dtype)
        self.tier_slot = np.full(self.n_tiers, -1, dtype=np.int64)

        self.dU_rst   = xp.empty((self.K, 6, 3 * self.Np), dtype=dtype)
        self.flux_buf = xp.empty((self.K, 6, 4 * self.Nfp), dtype=dtype)
        self.lift_buf = xp.empty((self.K, 6, self.Np), dtype=dtype)

        # Metal elements ordered by ascending tier -> per-tier prefix counts
        metal_idx_np = np.where(np.asarray(metal_mask, dtype=bool))[0]
        self.K_metal = int(len(metal_idx_np))
        self.metal_idx = xp.asarray(metal_idx_np, dtype=idx_dtype)
        self.metal_tier_starts = np.array(
            [int(np.searchsorted(metal_idx_np, s)) for s in self.tier_starts], dtype=np.int64
        )
        self.metal_tier_ends = np.array(
            [int(np.searchsorted(metal_idx_np, e)) for e in self.tier_ends], dtype=np.int64
        )
        self.wp2 = dtype(wp2)
        self.gam = dtype(gamma)
        self.J = xp.zeros((self.K_metal, 3, self.Np), dtype=dtype)
        self.RJ_ring = [xp.zeros((self.K_metal, 3, self.Np), dtype=dtype) for _ in range(3)]
        self.dJ = xp.zeros((self.K_metal, 3, self.Np), dtype=dtype)

        self.src = None
        if src_params is not None and self.K_metal > 0:
            xm = dev(np.ascontiguousarray(src_params['xm']))
            ym = dev(np.ascontiguousarray(src_params['ym']))
            zm = dev(np.ascontiguousarray(src_params['zm']))
            v = float(src_params['v'])
            g = 1.0 / np.sqrt(1.0 - v * v)
            sig = float(src_params['sigma'])
            th = np.deg2rad(float(src_params.get('theta_deg', 0.0)))
            sin_th = dtype(np.sin(th))
            cos_th = dtype(np.cos(th))
            dx0 = xm - dtype(src_params['x0'])
            dy = ym - dtype(src_params['y0'])
            s_perp = dx0 * cos_th - zm * sin_th
            s_par0 = dx0 * sin_th + zm * cos_th
            rho2 = s_perp * s_perp + dy * dy
            self.src = dict(
                s_perp=s_perp, dy=dy, s_par0=s_par0, rho2=rho2,
                sin_th=sin_th, cos_th=cos_th,
                v=v, q=float(src_params['q']),
                t_center=float(src_params['t_center']),
                ramp_len=float(src_params['ramp_len']),
                g_val=dtype(g), inv_sig=dtype(1.0 / sig),
                sig2=dtype(sig * sig),
                c_small=dtype(4.0 / (3.0 * SQRT_PI * sig ** 3)),
                eps_r3=dtype(1e-30 if dtype == np.float32 else 1e-300),
                is_gaussian=np.int32(1 if src_params.get('profile', 'gaussian') == "gaussian" else 0),
                erf=src_params.get('erf'),
            )

        # PML elements ordered by ascending tier -> per-tier prefix counts
        pml_idx_np = np.where(np.asarray(pml_mask, dtype=bool))[0]
        self.K_pml = int(len(pml_idx_np))
        self.pml_idx = xp.asarray(pml_idx_np, dtype=idx_dtype)
        self.pml_tier_starts = np.array(
            [int(np.searchsorted(pml_idx_np, s)) for s in self.tier_starts], dtype=np.int64
        )
        self.pml_tier_ends = np.array(
            [int(np.searchsorted(pml_idx_np, e)) for e in self.tier_ends], dtype=np.int64
        )
        self.pml_coeffs = pml_coeffs
        self.pml_alpha = dtype(pml_alpha)
        if absorber == "pml" and self.K_pml > 0:
            self.P = xp.zeros((self.K_pml, 18, self.Np), dtype=dtype)
            self.RP_ring = [xp.zeros((self.K_pml, 18, self.Np), dtype=dtype) for _ in range(3)]
            self.dP = xp.zeros((self.K_pml, 18, self.Np), dtype=dtype)
        else:
            self.P = self.RP_ring = self.dP = None

        # Curved Tet10 elements ordered by ascending tier -> per-tier prefix counts
        self.curved = None
        if curved_ops is not None and len(curved_ops['curved_idx']) > 0:
            c_idx_np = np.asarray(curved_ops['curved_idx'], dtype=np.int64)
            # Ensure ascending order so prefix slicing matches tier_ends
            c_ord = np.argsort(c_idx_np)
            c_idx_np = c_idx_np[c_ord]
            K_c = len(c_idx_np)
            Nqf = int(curved_ops['Nqf'])
            vM_full = np.asarray(op['vmapM']).reshape(self.K, 4 * self.Nfp)
            vP_full = np.asarray(op['vmapP']).reshape(self.K, 4 * self.Nfp)
            mB_full = np.asarray(op['mapB']).reshape(self.K, 4 * self.Nfp)
            cv = dict(
                idx=xp.asarray(c_idx_np, dtype=idx_dtype),
                K_c=K_c,
                Nqf=Nqf,
                tier_ends=np.array(
                    [int(np.searchsorted(c_idx_np, e)) for e in self.tier_ends], dtype=np.int64
                ),
                P_face_T=dev(np.ascontiguousarray(curved_ops['P_face'].T)),
                Lq_all=dev(np.ascontiguousarray(curved_ops['Lq_all'])),
                nx_q=dev(np.ascontiguousarray(curved_ops['nx_q'][c_ord])),
                ny_q=dev(np.ascontiguousarray(curved_ops['ny_q'][c_ord])),
                nz_q=dev(np.ascontiguousarray(curved_ops['nz_q'][c_ord])),
                wsJ_q=dev(np.ascontiguousarray(curved_ops['wsJ_q'][c_ord])),
                vmapM_c=xp.asarray(np.ascontiguousarray(vM_full[c_idx_np]), dtype=idx_dtype),
                vmapP_c=xp.asarray(np.ascontiguousarray(vP_full[c_idx_np]), dtype=idx_dtype),
                mapB_c=xp.asarray(np.ascontiguousarray(mB_full[c_idx_np]), dtype=xp.bool_),
                dUn_c=xp.empty((K_c, 6, 4 * self.Nfp), dtype=dtype),
                dUq_c=xp.empty((K_c, 6, 4 * Nqf), dtype=dtype),
                fq_c=xp.empty((K_c, 6, 4 * Nqf), dtype=dtype),
                rlift_c=xp.empty((K_c, 6, self.Np), dtype=dtype),
            )
            if self.is_cupy:
                cv['Dx_T']   = dev(np.ascontiguousarray(curved_ops['Dx'][c_ord].transpose(1, 2, 0)))
                cv['Dy_T']   = dev(np.ascontiguousarray(curved_ops['Dy'][c_ord].transpose(1, 2, 0)))
                cv['Dz_T']   = dev(np.ascontiguousarray(curved_ops['Dz'][c_ord].transpose(1, 2, 0)))
                cv['Minv_T'] = dev(np.ascontiguousarray(curved_ops['Minv'][c_ord].transpose(1, 2, 0)))
                cv['Uc_T']   = xp.empty((6, self.Np, K_c), dtype=dtype)
                cv['Rc_T']   = xp.empty((6, self.Np, K_c), dtype=dtype)
            else:
                cv['Dx']   = dev(np.ascontiguousarray(curved_ops['Dx'][c_ord]))
                cv['Dy']   = dev(np.ascontiguousarray(curved_ops['Dy'][c_ord]))
                cv['Dz']   = dev(np.ascontiguousarray(curved_ops['Dz'][c_ord]))
                cv['Minv'] = dev(np.ascontiguousarray(curved_ops['Minv'][c_ord]))
            self.curved = cv

        self.raw_kernels = _get_lts_raw_kernels(xp, dtype, idx_dtype) if self.is_cupy else None

    def field_component(self, c):
        """Return (K, Np) view of field component c in [0..5] (Hx..Ez) for PointSampler."""
        return self.U[:, c, :]

    # ------------------------------------------------------------ RHS on prefix
    def compute_rhs_prefix(self, l_max, t_sim):
        """Evaluate semidiscrete RHS ONLY on active tiers 0..l_max ([0 : tier_ends[l_max]])."""
        xp = self.xp
        K_act = int(self.tier_ends[l_max])
        if K_act == 0:
            return
        Np, Nfp = self.Np, self.Nfp
        dt = self.dtype

        # 1. Zero-copy contiguous GEMM on active prefix [0 : K_act]
        xp.matmul(self.U[:K_act].reshape(K_act * 6, Np), self.D_all,
                  out=self.dU_rst[:K_act].reshape(K_act * 6, 3 * Np))

        # 2. Upwind numerical flux on [0 : K_act]
        if self.is_cupy:
            nface = K_act * 4 * Nfp
            self.raw_kernels['dgtd_lts_flux_affine'](
                ((nface + 255) // 256,), (256,),
                (self.U, self.vmapM, self.vmapP, self.mapB,
                 self.nx, self.ny, self.nz, self.half_Fscale,
                 self.flux_buf,
                 np.int64(K_act), np.int32(Np), np.int32(Nfp), self.bc_mode),
            )
        else:
            self._flux_numpy(K_act)

        # 3. Zero-copy contiguous surface LIFT GEMM on [0 : K_act]
        xp.matmul(self.flux_buf[:K_act].reshape(K_act * 6, 4 * Nfp), self.LIFTT,
                  out=self.lift_buf[:K_act].reshape(K_act * 6, Np))

        # 4. Physical curl + lift on [0 : K_act]
        if self.is_cupy:
            total = K_act * Np
            self.raw_kernels['dgtd_lts_curl_affine'](
                ((total + 255) // 256,), (256,),
                (self.dU_rst,
                 self.rx, self.ry, self.rz,
                 self.sx, self.sy, self.sz,
                 self.tx, self.ty, self.tz,
                 self.lift_buf, self.dU,
                 np.int64(K_act), np.int32(Np)),
            )
        else:
            self._curl_numpy(K_act)

        # 4b. Curved Tet10 overwrite ONLY on active curved elements
        if self.curved is not None:
            K_c_act = int(self.curved['tier_ends'][l_max])
            if K_c_act > 0:
                self._curved_rhs_prefix(K_c_act)

        # 5. Drude ADE + electron source ONLY on active metal elements
        K_m_act = int(self.metal_tier_ends[l_max])
        if self.src is not None and K_m_act > 0:
            s = self.src
            s_e = dt(s['v'] * (t_sim - s['t_center']))
            qg_ramp = dt(s['q'] * float(s['g_val']) * ramp_factor(t_sim, s['ramp_len']))
            if self.is_cupy:
                total = K_m_act * Np
                self.raw_kernels['dgtd_lts_drude_source'](
                    ((total + 255) // 256,), (256,),
                    (s['s_perp'], s['dy'], s['s_par0'], s['rho2'],
                     self.metal_idx, self.U, self.J, self.dU, self.dJ,
                     s_e, s['sin_th'], s['cos_th'], s['g_val'], s['inv_sig'],
                     s['sig2'], qg_ramp, s['c_small'], s['eps_r3'],
                     self.wp2, self.gam, s['is_gaussian'],
                     np.int64(K_m_act), np.int32(Np)),
                )
            else:
                self._drude_source_numpy(K_m_act, s_e, qg_ramp)

        # 6. 3D CFS-UPML ONLY on active PML elements (skipped on fine tiers!)
        K_p_act = int(self.pml_tier_ends[l_max])
        if self.P is not None and K_p_act > 0:
            if self.is_cupy:
                total = K_p_act * Np
                kern = self.raw_kernels['dgtd_lts_pml_axis']
                for ax in range(3):
                    co = self.pml_coeffs[ax]
                    kern(
                        ((total + 255) // 256,), (256,),
                        (co['s1'], co['a_s1'], co['c_u'], co['c_phi'], co['c_psi'], co['c_chi'],
                         self.pml_idx, self.U, self.P, self.dU, self.dP,
                         self.pml_alpha, np.int32(ax), np.int64(K_p_act), np.int32(Np)),
                    )
            else:
                self._pml_numpy(K_p_act)

    # ------------------------------------------------------------ Multirate AB3
    def _ab_advance_slice(self, U, ring, slot, s, e, h_tier, order):
        if e <= s:
            return
        w0, w1, w2 = _AB_WEIGHTS_FULL[order]
        dt = self.dtype
        c0, c1, c2 = dt(h_tier * w0), dt(h_tier * w1), dt(h_tier * w2)
        r0 = ring[slot]
        r1 = ring[(slot - 1) % 3]
        r2 = ring[(slot - 2) % 3]
        if self.is_cupy:
            u_sl = U[s:e]
            n_vals = int(u_sl.size)
            self.raw_kernels['dgtd_lts_ab3_advance'](
                ((n_vals + 255) // 256,), (256,),
                (u_sl, r0[s:e], r1[s:e], r2[s:e], c0, c1, c2, np.int64(n_vals)),
            )
        else:
            U[s:e] += c0 * r0[s:e] + c1 * r1[s:e] + c2 * r2[s:e]

    def _record_rhs_prefix(self, l_max):
        """Rotate per-tier ring slot and store newly evaluated RHS (1 copy, zero shift)."""
        for l in range(l_max + 1):
            sl = int((self.tier_slot[l] + 1) % 3)
            self.tier_slot[l] = sl
            s, e = int(self.tier_starts[l]), int(self.tier_ends[l])
            if e > s:
                self.R_ring[sl][s:e] = self.dU[s:e]
            sm, em = int(self.metal_tier_starts[l]), int(self.metal_tier_ends[l])
            if em > sm:
                self.RJ_ring[sl][sm:em] = self.dJ[sm:em]
            if self.P is not None:
                sp, ep = int(self.pml_tier_starts[l]), int(self.pml_tier_ends[l])
                if ep > sp:
                    self.RP_ring[sl][sp:ep] = self.dP[sp:ep]

    def step_macro(self, t_start, dt0):
        """
        Advance ALL tiers synchronously across one full macro-step
        t_start -> t_start + 2^(n_tiers - 1) * dt0.
        """
        L = self.n_tiers
        n_sub = self.substeps_per_macro
        dt = self.dtype
        stride_e = 6 * self.Np

        for m in range(n_sub):
            t_m = t_start + m * dt0

            # Highest tier starting a step at sub-step m (largest l with 2^l | m)
            if m == 0:
                l_eval = L - 1
            else:
                l_eval = int((m & -m).bit_length() - 1)

            # Interpolate coarse halo in tier (l_eval + 1) to exact midpoint theta = 1/2
            has_halo = (l_eval + 1 < L) and (len(self.halo_idx[l_eval]) > 0)
            if has_halo:
                c_tier = l_eval + 1
                h_idx = self.halo_idx[l_eval]
                h_sav = self.halo_saved[l_eval]
                ord_c = min(3, int(self.tier_step[c_tier]) + 1)
                w0, w1, w2 = _AB_WEIGHTS_HALF[ord_c]
                hc = dt0 * (1 << c_tier)
                c0, c1, c2 = dt(hc * w0), dt(hc * w1), dt(hc * w2)
                sc = int(self.tier_slot[c_tier])
                r0 = self.R_ring[sc]
                r1 = self.R_ring[(sc - 1) % 3]
                r2 = self.R_ring[(sc - 2) % 3]
                if self.is_cupy:
                    n_h = len(h_idx)
                    total = n_h * stride_e
                    self.raw_kernels['dgtd_lts_halo_interp'](
                        ((total + 255) // 256,), (256,),
                        (self.U, h_sav, r0, r1, r2, h_idx, c0, c1, c2,
                         np.int64(n_h), np.int32(stride_e)),
                    )
                else:
                    h_sav[:] = self.U[h_idx]
                    self.U[h_idx] = h_sav + c0 * r0[h_idx] + c1 * r1[h_idx] + c2 * r2[h_idx]

            # Evaluate RHS ONLY on active prefix [0 : tier_ends[l_eval]]
            self.compute_rhs_prefix(l_eval, t_m)

            # Restore coarse halo back to its unadvanced clock
            if has_halo:
                h_idx = self.halo_idx[l_eval]
                h_sav = self.halo_saved[l_eval]
                if self.is_cupy:
                    n_h = len(h_idx)
                    total = n_h * stride_e
                    self.raw_kernels['dgtd_lts_halo_restore'](
                        ((total + 255) // 256,), (256,),
                        (self.U, h_sav, h_idx, np.int64(n_h), np.int32(stride_e)),
                    )
                else:
                    self.U[h_idx] = h_sav

            # Record new RHS into per-tier ring buffers for tiers 0..l_eval
            self._record_rhs_prefix(l_eval)

            # Highest tier completing its step at t_{m+1}: largest l with 2^l | (m + 1)
            m1 = m + 1
            l_adv = min(L - 1, int((m1 & -m1).bit_length() - 1))
            for l in range(l_adv + 1):
                order_l = min(3, int(self.tier_step[l]) + 1)
                h_l = dt0 * (1 << l)
                sl = int(self.tier_slot[l])
                self._ab_advance_slice(
                    self.U, self.R_ring, sl,
                    int(self.tier_starts[l]), int(self.tier_ends[l]), h_l, order_l,
                )
                if self.K_metal > 0:
                    self._ab_advance_slice(
                        self.J, self.RJ_ring, sl,
                        int(self.metal_tier_starts[l]), int(self.metal_tier_ends[l]),
                        h_l, order_l,
                    )
                if self.P is not None:
                    self._ab_advance_slice(
                        self.P, self.RP_ring, sl,
                        int(self.pml_tier_starts[l]), int(self.pml_tier_ends[l]),
                        h_l, order_l,
                    )
                self.tier_step[l] += 1

        return t_start + n_sub * dt0

    # ------------------------------------------------------------ Curved prefix
    def _curved_rhs_prefix(self, K_c_act):
        xp = self.xp
        cv = self.curved
        Np, Nfp, Nqf = self.Np, self.Nfp, cv['Nqf']
        dUn = cv['dUn_c'][:K_c_act]
        dUq = cv['dUq_c'][:K_c_act]
        fq  = cv['fq_c'][:K_c_act]
        rlift = cv['rlift_c'][:K_c_act]

        if self.is_cupy:
            nfc = K_c_act * 4 * Nfp
            self.raw_kernels['dgtd_lts_curved_jump'](
                ((nfc + 255) // 256,), (256,),
                (self.U, cv['vmapM_c'], cv['vmapP_c'], cv['mapB_c'], dUn,
                 np.int64(K_c_act), np.int32(Np), np.int32(Nfp), self.bc_mode),
            )
            xp.matmul(dUn.reshape(K_c_act * 6, 4 * Nfp), cv['P_face_T'],
                      out=dUq.reshape(K_c_act * 6, 4 * Nqf))
            nqc = K_c_act * 4 * Nqf
            self.raw_kernels['dgtd_lts_curved_flux'](
                ((nqc + 255) // 256,), (256,),
                (dUq, cv['nx_q'], cv['ny_q'], cv['nz_q'], cv['wsJ_q'], fq,
                 np.int64(K_c_act), np.int32(4 * Nqf)),
            )
            xp.matmul(fq.reshape(K_c_act * 6, 4 * Nqf), cv['Lq_all'],
                      out=rlift.reshape(K_c_act * 6, Np))
            grid = ((K_c_act + 127) // 128, Np)
            block = (128, 1)
            self.raw_kernels['dgtd_lts_curved_gather'](
                grid, block,
                (self.U, rlift, cv['idx'], cv['Uc_T'], cv['Rc_T'],
                 np.int64(K_c_act), np.int32(Np)),
            )
            self.raw_kernels['dgtd_lts_curved_vol_lift'](
                grid, block,
                (cv['Dx_T'], cv['Dy_T'], cv['Dz_T'], cv['Minv_T'],
                 cv['Uc_T'], cv['Rc_T'], cv['idx'], self.dU,
                 np.int64(cv['K_c']), np.int64(K_c_act), np.int32(Np)),
            )
        else:
            idx = cv['idx'][:K_c_act]
            U_c = np.ascontiguousarray(self.U[idx].transpose(0, 2, 1))   # (K_c_act, Np, 6)
            Ux = np.matmul(cv['Dx'][:K_c_act], U_c)
            Uy = np.matmul(cv['Dy'][:K_c_act], U_c)
            Uz = np.matmul(cv['Dz'][:K_c_act], U_c)

            vM = cv['vmapM_c'][:K_c_act]
            vP = cv['vmapP_c'][:K_c_act]
            mB = cv['mapB_c'][:K_c_act]
            eM, nM = vM // Np, vM % Np
            eP, nP = vP // Np, vP % Np
            for c in range(6):
                uM = self.U[eM, c, nM]
                du = uM - self.U[eP, c, nP]
                if self.bc == "silver-muller":
                    du[mB] = uM[mB]
                elif c < 3:
                    du[mB] = 0.0
                else:
                    du[mB] = 2.0 * uM[mB]
                dUn[:, c, :] = du
            np.matmul(dUn.reshape(K_c_act * 6, 4 * Nfp), cv['P_face_T'],
                      out=dUq.reshape(K_c_act * 6, 4 * Nqf))
            dHx, dHy, dHz = dUq[:, 0, :], dUq[:, 1, :], dUq[:, 2, :]
            dEx, dEy, dEz = dUq[:, 3, :], dUq[:, 4, :], dUq[:, 5, :]
            nx = cv['nx_q'][:K_c_act]; ny = cv['ny_q'][:K_c_act]
            nz = cv['nz_q'][:K_c_act]; wsJ = cv['wsJ_q'][:K_c_act]
            ndH = nx * dHx + ny * dHy + nz * dHz
            ndE = nx * dEx + ny * dEy + nz * dEz
            nxEx = ny * dEz - nz * dEy; nxEy = nz * dEx - nx * dEz; nxEz = nx * dEy - ny * dEx
            nxHx = ny * dHz - nz * dHy; nxHy = nz * dHx - nx * dHz; nxHz = nx * dHy - ny * dHx
            fq[:, 0, :] = wsJ * (-nxEx - (dHx - ndH * nx))
            fq[:, 1, :] = wsJ * (-nxEy - (dHy - ndH * ny))
            fq[:, 2, :] = wsJ * (-nxEz - (dHz - ndH * nz))
            fq[:, 3, :] = wsJ * ( nxHx - (dEx - ndE * nx))
            fq[:, 4, :] = wsJ * ( nxHy - (dEy - ndE * ny))
            fq[:, 5, :] = wsJ * ( nxHz - (dEz - ndE * nz))
            np.matmul(fq.reshape(K_c_act * 6, 4 * Nqf), cv['Lq_all'],
                      out=rlift.reshape(K_c_act * 6, Np))
            lift_c = np.matmul(cv['Minv'][:K_c_act], np.ascontiguousarray(rlift.transpose(0, 2, 1)))
            self.dU[idx, 0, :] =  (Uy[:, :, 5] - Uz[:, :, 4]) + lift_c[:, :, 0]
            self.dU[idx, 1, :] =  (Uz[:, :, 3] - Ux[:, :, 5]) + lift_c[:, :, 1]
            self.dU[idx, 2, :] =  (Ux[:, :, 4] - Uy[:, :, 3]) + lift_c[:, :, 2]
            self.dU[idx, 3, :] = -(Uy[:, :, 2] - Uz[:, :, 1]) + lift_c[:, :, 3]
            self.dU[idx, 4, :] = -(Uz[:, :, 0] - Ux[:, :, 2]) + lift_c[:, :, 4]
            self.dU[idx, 5, :] = -(Ux[:, :, 1] - Uy[:, :, 0]) + lift_c[:, :, 5]

    # ------------------------------------------------------------ NumPy fallbacks
    def _flux_numpy(self, K_act):
        Np, Nfp = self.Np, self.Nfp
        nfp4 = 4 * Nfp
        vM = self.vmapM[:K_act * nfp4].reshape(K_act, nfp4)
        vP = self.vmapP[:K_act * nfp4].reshape(K_act, nfp4)
        mapB = self.mapB[:K_act]
        eM, nM = vM // Np, vM % Np
        eP, nP = vP // Np, vP % Np
        dU = np.empty((K_act, 6, nfp4), dtype=self.dtype)
        for c in range(6):
            uM = self.U[eM, c, nM]
            du = uM - self.U[eP, c, nP]
            if self.bc == "silver-muller":
                du[mapB] = uM[mapB]
            elif c < 3:
                du[mapB] = 0.0
            else:
                du[mapB] = 2.0 * uM[mapB]
            dU[:, c, :] = du
        nx = np.repeat(self.nx[:K_act], Nfp, axis=1)
        ny = np.repeat(self.ny[:K_act], Nfp, axis=1)
        nz = np.repeat(self.nz[:K_act], Nfp, axis=1)
        hf = np.repeat(self.half_Fscale[:K_act], Nfp, axis=1)
        dHx, dHy, dHz = dU[:, 0, :], dU[:, 1, :], dU[:, 2, :]
        dEx, dEy, dEz = dU[:, 3, :], dU[:, 4, :], dU[:, 5, :]
        ndH = nx * dHx + ny * dHy + nz * dHz
        ndE = nx * dEx + ny * dEy + nz * dEz
        nxEx = ny * dEz - nz * dEy; nxEy = nz * dEx - nx * dEz; nxEz = nx * dEy - ny * dEx
        nxHx = ny * dHz - nz * dHy; nxHy = nz * dHx - nx * dHz; nxHz = nx * dHy - ny * dHx
        self.flux_buf[:K_act, 0, :] = hf * (-nxEx - (dHx - ndH * nx))
        self.flux_buf[:K_act, 1, :] = hf * (-nxEy - (dHy - ndH * ny))
        self.flux_buf[:K_act, 2, :] = hf * (-nxEz - (dHz - ndH * nz))
        self.flux_buf[:K_act, 3, :] = hf * ( nxHx - (dEx - ndE * nx))
        self.flux_buf[:K_act, 4, :] = hf * ( nxHy - (dEy - ndE * ny))
        self.flux_buf[:K_act, 5, :] = hf * ( nxHz - (dEz - ndE * nz))

    def _curl_numpy(self, K_act):
        Np = self.Np
        dr = self.dU_rst[:K_act, :, 0:Np]
        ds = self.dU_rst[:K_act, :, Np:2 * Np]
        dt = self.dU_rst[:K_act, :, 2 * Np:3 * Np]
        rx, ry, rz = self.rx[:K_act, None], self.ry[:K_act, None], self.rz[:K_act, None]
        sx, sy, sz = self.sx[:K_act, None], self.sy[:K_act, None], self.sz[:K_act, None]
        tx, ty, tz = self.tx[:K_act, None], self.ty[:K_act, None], self.tz[:K_act, None]
        cHx = (ry * dr[:, 2] + sy * ds[:, 2] + ty * dt[:, 2]) - (rz * dr[:, 1] + sz * ds[:, 1] + tz * dt[:, 1])
        cHy = (rz * dr[:, 0] + sz * ds[:, 0] + tz * dt[:, 0]) - (rx * dr[:, 2] + sx * ds[:, 2] + tx * dt[:, 2])
        cHz = (rx * dr[:, 1] + sx * ds[:, 1] + tx * dt[:, 1]) - (ry * dr[:, 0] + sy * ds[:, 0] + ty * dt[:, 0])
        cEx = (ry * dr[:, 5] + sy * ds[:, 5] + ty * dt[:, 5]) - (rz * dr[:, 4] + sz * ds[:, 4] + tz * dt[:, 4])
        cEy = (rz * dr[:, 3] + sz * ds[:, 3] + tz * dt[:, 3]) - (rx * dr[:, 5] + sx * ds[:, 5] + tx * dt[:, 5])
        cEz = (rx * dr[:, 4] + sx * ds[:, 4] + tx * dt[:, 4]) - (ry * dr[:, 3] + sy * ds[:, 3] + ty * dt[:, 3])
        self.dU[:K_act, 0] =  cEx + self.lift_buf[:K_act, 0]
        self.dU[:K_act, 1] =  cEy + self.lift_buf[:K_act, 1]
        self.dU[:K_act, 2] =  cEz + self.lift_buf[:K_act, 2]
        self.dU[:K_act, 3] = -cHx + self.lift_buf[:K_act, 3]
        self.dU[:K_act, 4] = -cHy + self.lift_buf[:K_act, 4]
        self.dU[:K_act, 5] = -cHz + self.lift_buf[:K_act, 5]

    def _drude_source_numpy(self, K_m_act, s_e, qg_ramp):
        s = self.src
        dt = self.dtype
        idx = self.metal_idx[:K_m_act]
        s_perp = s['s_perp'][:K_m_act]
        dy = s['dy'][:K_m_act]
        s_par = s['s_par0'][:K_m_act] - s_e
        rho2 = s['rho2'][:K_m_act]
        gs = s['g_val'] * s_par
        if s['is_gaussian']:
            r2 = rho2 + gs * gs
            r = np.sqrt(r2)
            u = r * s['inv_sig']
            erf_fn = s['erf']
            if erf_fn is None:
                from scipy.special import erf as erf_fn
            erf_u = erf_fn(u).astype(dt, copy=False)
            f = erf_u - dt(2.0 / SQRT_PI) * u * np.exp(-u * u)
            coef = np.where(u < dt(1e-3), s['c_small'],
                            f / np.maximum(r2 * r, s['eps_r3']))
        else:
            coef = (rho2 + gs * gs + s['sig2']) ** dt(-1.5)
        a = qg_ramp * coef
        dx = s_perp * s['cos_th'] + s_par * s['sin_th']
        dz = -s_perp * s['sin_th'] + s_par * s['cos_th']
        self.dJ[:K_m_act, 0] = self.wp2 * (self.U[idx, 3] + a * dx) - self.gam * self.J[:K_m_act, 0]
        self.dJ[:K_m_act, 1] = self.wp2 * (self.U[idx, 4] + a * dy) - self.gam * self.J[:K_m_act, 1]
        self.dJ[:K_m_act, 2] = self.wp2 * (self.U[idx, 5] + a * dz) - self.gam * self.J[:K_m_act, 2]
        self.dU[idx, 3] -= self.J[:K_m_act, 0]
        self.dU[idx, 4] -= self.J[:K_m_act, 1]
        self.dU[idx, 5] -= self.J[:K_m_act, 2]

    def _pml_numpy(self, K_p_act):
        idx = self.pml_idx[:K_p_act]
        a = self.pml_alpha
        for c in range(6):
            co = self.pml_coeffs[c % 3]
            u = self.U[idx, c]
            phi = self.P[:K_p_act, 3 * c]
            psi = self.P[:K_p_act, 3 * c + 1]
            chi = self.P[:K_p_act, 3 * c + 2]
            w = u - phi
            self.dP[:K_p_act, 3 * c]     = co['s1'][:K_p_act] * u - co['a_s1'][:K_p_act] * phi
            self.dP[:K_p_act, 3 * c + 1] = w - a * psi
            self.dP[:K_p_act, 3 * c + 2] = psi - a * chi
            self.dU[idx, c] -= (co['c_u'][:K_p_act] * u + co['c_phi'][:K_p_act] * phi
                                + co['c_psi'][:K_p_act] * psi - co['c_chi'][:K_p_act] * chi)
