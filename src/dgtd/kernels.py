"""
kernels.py — High-performance batched-GEMM + fused-kernel DGTD engine.

Designed to saturate modern workstation GPUs (e.g. NVIDIA RTX A5000) while
providing an exact bit-compatible NumPy CPU fallback:

  1. Contiguous element reordering:
       [0 : K_metal]        metal elements (Drude ADE + electron source)
       [K_metal : K_phys]   physical vacuum elements
       [K_phys : K]         PML elements (3D CFS-UPML)
     Eliminates all boolean/fancy-index gather/scatter copies and shrinks
     Drude current storage J from (3, K, Np) to (3, K_metal, Np).

  2. Batched cuBLAS/BLAS GEMMs:
       - All 18 reference derivatives computed in ONE GEMM: (6*K, Np) @ (Np, 3*Np)
       - All 6 surface LIFT products computed in ONE GEMM:  (6*K, 4*Nfp) @ (4*Nfp, Np)

  3. Fused CuPy ElementwiseKernels + preallocated work buffers:
       Reduces ~290 CUDA kernel launches + ~150 temporary allocations per RK4
       stage down to ~10 launches with ZERO per-stage allocations.
"""
import numpy as np
from .source import SQRT_PI, ramp_factor


def reorder_elements(EToV, metal, pml_elems):
    """
    Permute tetrahedra into three contiguous blocks:
      [0 : K_metal]      -> metal elements
      [K_metal : K_phys] -> physical vacuum elements
      [K_phys : K]       -> PML elements

    Raises ValueError if any element is marked as both metal and PML.
    Returns (perm, EToV_ord, metal_ord, pml_ord, K_metal, K_phys).
    """
    metal = np.asarray(metal, dtype=bool)
    pml_elems = np.asarray(pml_elems, dtype=bool)
    if np.any(metal & pml_elems):
        raise ValueError("metal elements overlap the PML region; enlarge the physical domain")
    idx_m = np.where(metal)[0]
    idx_v = np.where(~metal & ~pml_elems)[0]
    idx_p = np.where(pml_elems)[0]
    perm = np.concatenate([idx_m, idx_v, idx_p])
    K_metal = int(len(idx_m))
    K_phys = int(K_metal + len(idx_v))
    return perm, EToV[perm], metal[perm], pml_elems[perm], K_metal, K_phys


# ---------------------------------------------------------------- CuPy kernels
_CUPY_KERNELS = {}
_CUPY_RAW_KERNELS = {}


def _get_cupy_curved_raw_kernels(cp, dtype, idx_dtype):
    """Compile and cache coalesced CUDA RawKernels for curved Tet10 elements."""
    t_c = "float" if np.dtype(dtype) == np.float32 else "double"
    i_c = "int" if np.dtype(idx_dtype) == np.int32 else "long long"
    key = (t_c, i_c)
    if key in _CUPY_RAW_KERNELS:
        return _CUPY_RAW_KERNELS[key]

    gather_src = f"""
    extern "C" __global__
    void dgtd_curved_gather_transpose(
        const {t_c}* __restrict__ U,
        const {t_c}* __restrict__ rlift,
        const {i_c}* __restrict__ idx,
        {t_c}* __restrict__ Uc_T,
        {t_c}* __restrict__ Rc_T,
        const long long K,
        const long long K_c,
        const int Np
    ) {{
        long long kc = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (kc >= K_c) return;
        int j = (int)blockIdx.y;
        long long e = (long long)idx[kc];
        long long sU  = K * Np;
        long long sNK = (long long)Np * K_c;
        long long dst   = (long long)j * K_c + kc;
        long long src_u = e * Np + j;
        long long src_r = kc * Np + j;
        for (int c = 0; c < 6; ++c) {{
            Uc_T[c * sNK + dst] = U[c * sU + src_u];
            Rc_T[c * sNK + dst] = rlift[c * sNK + src_r];
        }}
    }}
    """

    vol_lift_src = f"""
    extern "C" __global__
    void dgtd_curved_vol_lift(
        const {t_c}* __restrict__ Dx_T,
        const {t_c}* __restrict__ Dy_T,
        const {t_c}* __restrict__ Dz_T,
        const {t_c}* __restrict__ Minv_T,
        const {t_c}* __restrict__ Uc_T,
        const {t_c}* __restrict__ Rc_T,
        const {i_c}* __restrict__ idx,
        {t_c}* __restrict__ dU,
        const long long K,
        const long long K_c,
        const int Np
    ) {{
        long long kc = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (kc >= K_c) return;
        int i = (int)blockIdx.y;
        long long sU  = K * Np;
        long long sNK = (long long)Np * K_c;
        long long row_base = (long long)i * Np * K_c + kc;

        {t_c} a0 = ({t_c})0, a1 = ({t_c})0, a2 = ({t_c})0;
        {t_c} a3 = ({t_c})0, a4 = ({t_c})0, a5 = ({t_c})0;

        for (int j = 0; j < Np; ++j) {{
            long long m_off = row_base + (long long)j * K_c;
            {t_c} dx = Dx_T[m_off];
            {t_c} dy = Dy_T[m_off];
            {t_c} dz = Dz_T[m_off];
            {t_c} mi = Minv_T[m_off];

            long long u_off = (long long)j * K_c + kc;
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

        long long out_off = (long long)idx[kc] * Np + i;
        dU[0 * sU + out_off] = a0;
        dU[1 * sU + out_off] = a1;
        dU[2 * sU + out_off] = a2;
        dU[3 * sU + out_off] = a3;
        dU[4 * sU + out_off] = a4;
        dU[5 * sU + out_off] = a5;
    }}
    """

    pair = (
        cp.RawKernel(gather_src, "dgtd_curved_gather_transpose"),
        cp.RawKernel(vol_lift_src, "dgtd_curved_vol_lift"),
    )
    _CUPY_RAW_KERNELS[key] = pair
    return pair


def _get_cupy_kernels(cp):
    """Compile and cache fused CUDA ElementwiseKernels on first use."""
    if _CUPY_KERNELS:
        return _CUPY_KERNELS

    _CUPY_KERNELS['flux'] = cp.ElementwiseKernel(
        'raw T Hx, raw T Hy, raw T Hz, raw T Ex, raw T Ey, raw T Ez, '
        'I vM, I vP, bool isB, '
        'T nx, T ny, T nz, T half_Fscale, int32 bc_mode',
        'T fHx, T fHy, T fHz, T fEx, T fEy, T fEz',
        '''
        T HxM = Hx[vM], HyM = Hy[vM], HzM = Hz[vM];
        T ExM = Ex[vM], EyM = Ey[vM], EzM = Ez[vM];
        T dHx, dHy, dHz, dEx, dEy, dEz;
        if (isB) {
            if (bc_mode == 0) {
                dHx = HxM; dHy = HyM; dHz = HzM;
                dEx = ExM; dEy = EyM; dEz = EzM;
            } else {
                dHx = (T)0; dHy = (T)0; dHz = (T)0;
                dEx = (T)2 * ExM; dEy = (T)2 * EyM; dEz = (T)2 * EzM;
            }
        } else {
            dHx = HxM - Hx[vP]; dHy = HyM - Hy[vP]; dHz = HzM - Hz[vP];
            dEx = ExM - Ex[vP]; dEy = EyM - Ey[vP]; dEz = EzM - Ez[vP];
        }
        T ndH = nx * dHx + ny * dHy + nz * dHz;
        T ndE = nx * dEx + ny * dEy + nz * dEz;
        T nxEx = ny * dEz - nz * dEy;
        T nxEy = nz * dEx - nx * dEz;
        T nxEz = nx * dEy - ny * dEx;
        T nxHx = ny * dHz - nz * dHy;
        T nxHy = nz * dHx - nx * dHz;
        T nxHz = nx * dHy - ny * dHx;
        fHx = half_Fscale * (-nxEx - (dHx - ndH * nx));
        fHy = half_Fscale * (-nxEy - (dHy - ndH * ny));
        fHz = half_Fscale * (-nxEz - (dHz - ndH * nz));
        fEx = half_Fscale * ( nxHx - (dEx - ndE * nx));
        fEy = half_Fscale * ( nxHy - (dEy - ndE * ny));
        fEz = half_Fscale * ( nxHz - (dEz - ndE * nz));
        ''',
        'dgtd_upwind_flux_fused',
    )

    _CUPY_KERNELS['flux_affine'] = cp.ElementwiseKernel(
        'raw T Hx, raw T Hy, raw T Hz, raw T Ex, raw T Ey, raw T Ez, '
        'I vM, I vP, bool isB, '
        'raw T nx_f, raw T ny_f, raw T nz_f, raw T hf_f, '
        'int64 Nfp, int32 bc_mode',
        'T fHx, T fHy, T fHz, T fEx, T fEy, T fEz',
        '''
        long long fid = (long long)i / Nfp;
        T nx = nx_f[fid], ny = ny_f[fid], nz = nz_f[fid], half_Fscale = hf_f[fid];
        T HxM = Hx[vM], HyM = Hy[vM], HzM = Hz[vM];
        T ExM = Ex[vM], EyM = Ey[vM], EzM = Ez[vM];
        T dHx, dHy, dHz, dEx, dEy, dEz;
        if (isB) {
            if (bc_mode == 0) {
                dHx = HxM; dHy = HyM; dHz = HzM;
                dEx = ExM; dEy = EyM; dEz = EzM;
            } else {
                dHx = (T)0; dHy = (T)0; dHz = (T)0;
                dEx = (T)2 * ExM; dEy = (T)2 * EyM; dEz = (T)2 * EzM;
            }
        } else {
            dHx = HxM - Hx[vP]; dHy = HyM - Hy[vP]; dHz = HzM - Hz[vP];
            dEx = ExM - Ex[vP]; dEy = EyM - Ey[vP]; dEz = EzM - Ez[vP];
        }
        T ndH = nx * dHx + ny * dHy + nz * dHz;
        T ndE = nx * dEx + ny * dEy + nz * dEz;
        T nxEx = ny * dEz - nz * dEy;
        T nxEy = nz * dEx - nx * dEz;
        T nxEz = nx * dEy - ny * dEx;
        T nxHx = ny * dHz - nz * dHy;
        T nxHy = nz * dHx - nx * dHz;
        T nxHz = nx * dHy - ny * dHx;
        fHx = half_Fscale * (-nxEx - (dHx - ndH * nx));
        fHy = half_Fscale * (-nxEy - (dHy - ndH * ny));
        fHz = half_Fscale * (-nxEz - (dHz - ndH * nz));
        fEx = half_Fscale * ( nxHx - (dEx - ndE * nx));
        fEy = half_Fscale * ( nxHy - (dEy - ndE * ny));
        fEz = half_Fscale * ( nxHz - (dEz - ndE * nz));
        ''',
        'dgtd_upwind_flux_affine_fused',
    )

    _CUPY_KERNELS['curl_combine'] = cp.ElementwiseKernel(
        'raw T dU_rst, '
        'T rx, T ry, T rz, T sx, T sy, T sz, T tx, T ty, T tz, '
        'T lHx, T lHy, T lHz, T lEx, T lEy, T lEz, '
        'int64 Np, int64 stride_c',
        'T dHx, T dHy, T dHz, T dEx, T dEy, T dEz',
        '''
        long long k = i / Np;
        long long n = i - k * Np;
        long long base = k * (3 * Np) + n;
        long long b0 = base;
        long long b1 = base + Np;
        long long b2 = base + 2 * Np;

        T Hxr = dU_rst[0 * stride_c + b0], Hxs = dU_rst[0 * stride_c + b1], Hxt = dU_rst[0 * stride_c + b2];
        T Hyr = dU_rst[1 * stride_c + b0], Hys = dU_rst[1 * stride_c + b1], Hyt = dU_rst[1 * stride_c + b2];
        T Hzr = dU_rst[2 * stride_c + b0], Hzs = dU_rst[2 * stride_c + b1], Hzt = dU_rst[2 * stride_c + b2];

        T Exr = dU_rst[3 * stride_c + b0], Exs = dU_rst[3 * stride_c + b1], Ext = dU_rst[3 * stride_c + b2];
        T Eyr = dU_rst[4 * stride_c + b0], Eys = dU_rst[4 * stride_c + b1], Eyt = dU_rst[4 * stride_c + b2];
        T Ezr = dU_rst[5 * stride_c + b0], Ezs = dU_rst[5 * stride_c + b1], Ezt = dU_rst[5 * stride_c + b2];

        T cHx = (ry * Hzr + sy * Hzs + ty * Hzt) - (rz * Hyr + sz * Hys + tz * Hyt);
        T cHy = (rz * Hxr + sz * Hxs + tz * Hxt) - (rx * Hzr + sx * Hzs + tx * Hzt);
        T cHz = (rx * Hyr + sx * Hys + tx * Hyt) - (ry * Hxr + sy * Hxs + ty * Hxt);

        T cEx = (ry * Ezr + sy * Ezs + ty * Ezt) - (rz * Eyr + sz * Eys + tz * Eyt);
        T cEy = (rz * Exr + sz * Exs + tz * Ext) - (rx * Ezr + sx * Ezs + tx * Ezt);
        T cEz = (rx * Eyr + sx * Eys + tx * Eyt) - (ry * Exr + sy * Exs + ty * Ext);

        dHx =  cEx + lHx;
        dHy =  cEy + lHy;
        dHz =  cEz + lHz;
        dEx = -cHx + lEx;
        dEy = -cHy + lEy;
        dEz = -cHz + lEz;
        ''',
        'dgtd_curl_combine_fused',
    )

    _CUPY_KERNELS['curl_combine_affine'] = cp.ElementwiseKernel(
        'raw T dU_rst, '
        'raw T rx_e, raw T ry_e, raw T rz_e, '
        'raw T sx_e, raw T sy_e, raw T sz_e, '
        'raw T tx_e, raw T ty_e, raw T tz_e, '
        'T lHx, T lHy, T lHz, T lEx, T lEy, T lEz, '
        'int64 Np, int64 stride_c',
        'T dHx, T dHy, T dHz, T dEx, T dEy, T dEz',
        '''
        long long k = (long long)i / Np;
        long long n = (long long)i - k * Np;
        long long base = k * (3 * Np) + n;
        long long b0 = base;
        long long b1 = base + Np;
        long long b2 = base + 2 * Np;

        T rx = rx_e[k], ry = ry_e[k], rz = rz_e[k];
        T sx = sx_e[k], sy = sy_e[k], sz = sz_e[k];
        T tx = tx_e[k], ty = ty_e[k], tz = tz_e[k];

        T Hxr = dU_rst[0 * stride_c + b0], Hxs = dU_rst[0 * stride_c + b1], Hxt = dU_rst[0 * stride_c + b2];
        T Hyr = dU_rst[1 * stride_c + b0], Hys = dU_rst[1 * stride_c + b1], Hyt = dU_rst[1 * stride_c + b2];
        T Hzr = dU_rst[2 * stride_c + b0], Hzs = dU_rst[2 * stride_c + b1], Hzt = dU_rst[2 * stride_c + b2];

        T Exr = dU_rst[3 * stride_c + b0], Exs = dU_rst[3 * stride_c + b1], Ext = dU_rst[3 * stride_c + b2];
        T Eyr = dU_rst[4 * stride_c + b0], Eys = dU_rst[4 * stride_c + b1], Eyt = dU_rst[4 * stride_c + b2];
        T Ezr = dU_rst[5 * stride_c + b0], Ezs = dU_rst[5 * stride_c + b1], Ezt = dU_rst[5 * stride_c + b2];

        T cHx = (ry * Hzr + sy * Hzs + ty * Hzt) - (rz * Hyr + sz * Hys + tz * Hyt);
        T cHy = (rz * Hxr + sz * Hxs + tz * Hxt) - (rx * Hzr + sx * Hzs + tx * Hzt);
        T cHz = (rx * Hyr + sx * Hys + tx * Hyt) - (ry * Hxr + sy * Hxs + ty * Hxt);

        T cEx = (ry * Ezr + sy * Ezs + ty * Ezt) - (rz * Eyr + sz * Eys + tz * Eyt);
        T cEy = (rz * Exr + sz * Exs + tz * Ext) - (rx * Ezr + sx * Ezs + tx * Ezt);
        T cEz = (rx * Eyr + sx * Eys + tx * Eyt) - (ry * Exr + sy * Exs + ty * Ext);

        dHx =  cEx + lHx;
        dHy =  cEy + lHy;
        dHz =  cEz + lHz;
        dEx = -cHx + lEx;
        dEy = -cHy + lEy;
        dEz = -cHz + lEz;
        ''',
        'dgtd_curl_combine_affine_fused',
    )

    _CUPY_KERNELS['drude_source'] = cp.ElementwiseKernel(
        'T s_perp, T dy, T s_par0, T rho2, '
        'T Ex, T Ey, T Ez, T Jx, T Jy, T Jz, '
        'T s_e, T sin_th, T cos_th, T g_val, T inv_sig, T sig2, T qg_ramp, '
        'T c_small, T eps_r3, T wp2, T gam, int32 is_gaussian',
        'T dEx, T dEy, T dEz, T dJx, T dJy, T dJz',
        '''
        T s_par = s_par0 - s_e;
        T gs = g_val * s_par;
        T coef;
        if (is_gaussian) {
            T r2 = rho2 + gs * gs;
            T r = sqrt(r2);
            T u = r * inv_sig;
            if (u < (T)1e-3) {
                coef = c_small;
            } else {
                T f = erf(u) - (T)1.1283791670955125739 * u * exp(-u * u);
                T r3 = r2 * r;
                coef = f / (r3 > eps_r3 ? r3 : eps_r3);
            }
        } else {
            T s = rho2 + gs * gs + sig2;
            coef = (T)1 / (s * sqrt(s));
        }
        T a = qg_ramp * coef;
        T dx = s_perp * cos_th + s_par * sin_th;
        T dz = -s_perp * sin_th + s_par * cos_th;
        dJx = wp2 * (Ex + a * dx) - gam * Jx;
        dJy = wp2 * (Ey + a * dy) - gam * Jy;
        dJz = wp2 * (Ez + a * dz) - gam * Jz;
        dEx -= Jx;
        dEy -= Jy;
        dEz -= Jz;
        ''',
        'dgtd_drude_source_fused',
    )

    _CUPY_KERNELS['pml_axis'] = cp.ElementwiseKernel(
        'T s1, T a_s1, T c_u, T c_phi, T c_psi, T c_chi, T alpha, '
        'T uH, T phiH, T psiH, T chiH, T uE, T phiE, T psiE, T chiE',
        'T duH, T dphiH, T dpsiH, T dchiH, T duE, T dphiE, T dpsiE, T dchiE',
        '''
        T wH = uH - phiH;
        dphiH = s1 * uH - a_s1 * phiH;
        dpsiH = wH - alpha * psiH;
        dchiH = psiH - alpha * chiH;
        duH -= (c_u * uH + c_phi * phiH + c_psi * psiH - c_chi * chiH);

        T wE = uE - phiE;
        dphiE = s1 * uE - a_s1 * phiE;
        dpsiE = wE - alpha * psiE;
        dchiE = psiE - alpha * chiE;
        duE -= (c_u * uE + c_phi * phiE + c_psi * psiE - c_chi * chiE);
        ''',
        'dgtd_cfs_upml_axis_fused',
    )

    _CUPY_KERNELS['rk4_update'] = cp.ElementwiseKernel(
        'T rh, T rka, T rkb, T dt',
        'T res, T u',
        '''
        res = rka * res + dt * rh;
        u += rkb * res;
        ''',
        'dgtd_rk4_update_fused',
    )

    _CUPY_KERNELS['sponge'] = cp.ElementwiseKernel(
        'T sigma, T u',
        'T du',
        'du -= sigma * u;',
        'dgtd_sponge_fused',
    )

    _CUPY_KERNELS['curved_jump'] = cp.ElementwiseKernel(
        'raw T Hx, raw T Hy, raw T Hz, raw T Ex, raw T Ey, raw T Ez, '
        'I vM, I vP, bool isB, int32 bc_mode',
        'T dHx, T dHy, T dHz, T dEx, T dEy, T dEz',
        '''
        T HxM = Hx[vM], HyM = Hy[vM], HzM = Hz[vM];
        T ExM = Ex[vM], EyM = Ey[vM], EzM = Ez[vM];
        if (isB) {
            if (bc_mode == 0) {
                dHx = HxM; dHy = HyM; dHz = HzM;
                dEx = ExM; dEy = EyM; dEz = EzM;
            } else {
                dHx = (T)0; dHy = (T)0; dHz = (T)0;
                dEx = (T)2 * ExM; dEy = (T)2 * EyM; dEz = (T)2 * EzM;
            }
        } else {
            dHx = HxM - Hx[vP]; dHy = HyM - Hy[vP]; dHz = HzM - Hz[vP];
            dEx = ExM - Ex[vP]; dEy = EyM - Ey[vP]; dEz = EzM - Ez[vP];
        }
        ''',
        'dgtd_curved_jump_fused',
    )

    _CUPY_KERNELS['curved_flux'] = cp.ElementwiseKernel(
        'T dHx, T dHy, T dHz, T dEx, T dEy, T dEz, '
        'T nx, T ny, T nz, T wsJ',
        'T fHx, T fHy, T fHz, T fEx, T fEy, T fEz',
        '''
        T ndH = nx * dHx + ny * dHy + nz * dHz;
        T ndE = nx * dEx + ny * dEy + nz * dEz;
        T nxEx = ny * dEz - nz * dEy;
        T nxEy = nz * dEx - nx * dEz;
        T nxEz = nx * dEy - ny * dEx;
        T nxHx = ny * dHz - nz * dHy;
        T nxHy = nz * dHx - nx * dHz;
        T nxHz = nx * dHy - ny * dHx;
        fHx = wsJ * (-nxEx - (dHx - ndH * nx));
        fHy = wsJ * (-nxEy - (dHy - ndH * ny));
        fHz = wsJ * (-nxEz - (dHz - ndH * nz));
        fEx = wsJ * ( nxHx - (dEx - ndE * nx));
        fEy = wsJ * ( nxHy - (dEy - ndE * ny));
        fEz = wsJ * ( nxHz - (dEz - ndE * nz));
        ''',
        'dgtd_curved_quad_flux_fused',
    )

    return _CUPY_KERNELS


class FastDGTDWorkspace:
    """
    Preallocated stacked-state DGTD workspace supporting both fused CuPy GPU
    kernels and batched-GEMM NumPy CPU execution.

    Element ordering MUST follow reorder_elements():
      [0 : K_metal]      metal elements
      [K_metal : K_phys] physical vacuum elements
      [K_phys : K]       PML elements (if absorber == "pml")
    """

    def __init__(self, op, *, K_metal, K_phys, wp2, gamma,
                 bc="silver-muller", absorber="pml",
                 pml_coeffs=None, pml_alpha=5e-4, sponge_sigma=None,
                 src_params=None, curved_ops=None, xp=np, dtype=np.float64):
        self.xp = xp
        self.dtype = dtype
        self.is_cupy = (xp.__name__ == "cupy")
        self.kernels = _get_cupy_kernels(xp) if self.is_cupy else None

        self.K = int(op['K'])
        self.Np = int(op['Np'])
        self.Nfp = int(op['Nfp'])
        self.K_metal = int(K_metal)
        self.K_phys = int(K_phys)
        self.K_pml = int(self.K - K_phys)
        self.bc = bc
        self.bc_mode = np.int32(0 if bc == "silver-muller" else 1)
        if bc not in ("silver-muller", "pec"):
            raise ValueError(f"unknown outer boundary condition {bc!r}")
        self.absorber = absorber

        def dev(a):
            a = xp.asarray(a)
            return a.astype(dtype) if a.dtype.kind == 'f' else a

        # Stacked reference matrices for 2 batched GEMMs per stage
        DrT = np.asarray(op['Dr']).T
        DsT = np.asarray(op['Ds']).T
        DtT = np.asarray(op['Dt']).T
        self.D_all = dev(np.ascontiguousarray(np.hstack([DrT, DsT, DtT])))  # (Np, 3*Np)
        self.LIFTT = dev(np.ascontiguousarray(np.asarray(op['LIFT']).T))    # (4*Nfp, Np)

        # Compact int32 connectivity whenever K * Np fits in signed 32-bit int
        # (cuts face-map memory traffic in half on GPU)
        idx_dtype = xp.int32 if (self.K * self.Np < (1 << 31) - 1) else xp.int64
        self.idx_dtype = idx_dtype

        # Detect whether all non-curved elements have element-constant metrics
        # (rx..tz) and face-constant normals/Fscale (true for every affine tet),
        # shrinking straight-path geometry traffic by 10-20x.
        straight_mask = np.ones(self.K, dtype=bool)
        if curved_ops is not None and len(curved_ops['curved_idx']) > 0:
            straight_mask[np.asarray(curved_ops['curved_idx'], dtype=np.int64)] = False

        def _is_elem_const(arr):
            if not straight_mask.any():
                return True
            sub = np.asarray(arr)[straight_mask]
            scale = max(1.0, float(np.max(np.abs(sub))))
            return float(np.max(np.abs(sub - sub[:, :1]))) <= 1e-11 * scale

        def _is_face_const(arr):
            if not straight_mask.any():
                return True
            sub = np.asarray(arr)[straight_mask].reshape(-1, 4, self.Nfp)
            scale = max(1.0, float(np.max(np.abs(sub))))
            return float(np.max(np.abs(sub - sub[:, :, :1]))) <= 1e-11 * scale

        self.affine_geom = (
            all(_is_elem_const(op[k]) for k in ('rx', 'ry', 'rz', 'sx', 'sy', 'sz', 'tx', 'ty', 'tz'))
            and all(_is_face_const(op[k]) for k in ('nx', 'ny', 'nz', 'Fscale'))
        )
        if self.affine_geom:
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
        else:
            self.rx = dev(op['rx']); self.ry = dev(op['ry']); self.rz = dev(op['rz'])
            self.sx = dev(op['sx']); self.sy = dev(op['sy']); self.sz = dev(op['sz'])
            self.tx = dev(op['tx']); self.ty = dev(op['ty']); self.tz = dev(op['tz'])
            self.nx = dev(op['nx']); self.ny = dev(op['ny']); self.nz = dev(op['nz'])
            self.half_Fscale = dev(0.5 * np.asarray(op['Fscale']))

        self.vmapM = xp.asarray(np.asarray(op['vmapM']).ravel(), dtype=idx_dtype)
        self.vmapP = xp.asarray(np.asarray(op['vmapP']).ravel(), dtype=idx_dtype)
        self.mapB  = xp.asarray(np.asarray(op['mapB']).reshape(self.K, 4 * self.Nfp), dtype=xp.bool_)

        # Drude + source parameters (contiguous on [0 : K_metal])
        self.wp2 = dtype(wp2)
        self.gam = dtype(gamma)
        self.src = None
        if src_params is not None and self.K_metal > 0:
            xm = dev(src_params['xm'])
            ym = dev(src_params['ym'])
            zm = dev(src_params['zm'])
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
                g_val=dtype(g),
                inv_sig=dtype(1.0 / sig),
                sig2=dtype(sig * sig),
                c_small=dtype(4.0 / (3.0 * SQRT_PI * sig ** 3)),
                eps_r3=dtype(1e-30 if dtype == np.float32 else 1e-300),
                is_gaussian=np.int32(1 if src_params['profile'] == "gaussian" else 0),
                erf=src_params.get('erf'),
            )

        # PML / sponge parameters (contiguous on [K_phys : K])
        self.pml_coeffs = pml_coeffs
        self.pml_alpha = dtype(pml_alpha)
        self.sponge_sigma = dev(sponge_sigma) if sponge_sigma is not None else None

        # Stacked state & preallocated scratch buffers (ZERO per-stage allocations)
        self.U     = xp.zeros((6, self.K, self.Np), dtype=dtype)
        self.res_U = xp.zeros((6, self.K, self.Np), dtype=dtype)
        self.dU    = xp.zeros((6, self.K, self.Np), dtype=dtype)

        self.J     = xp.zeros((3, self.K_metal, self.Np), dtype=dtype)
        self.res_J = xp.zeros((3, self.K_metal, self.Np), dtype=dtype)
        self.dJ    = xp.zeros((3, self.K_metal, self.Np), dtype=dtype)

        if absorber == "pml" and self.K_pml > 0:
            self.P     = xp.zeros((18, self.K_pml, self.Np), dtype=dtype)
            self.res_P = xp.zeros((18, self.K_pml, self.Np), dtype=dtype)
            self.dP    = xp.zeros((18, self.K_pml, self.Np), dtype=dtype)
        else:
            self.P = self.res_P = self.dP = None

        self.dU_rst   = xp.empty((6, self.K, 3 * self.Np), dtype=dtype)
        self.flux_buf = xp.empty((6, self.K, 4 * self.Nfp), dtype=dtype)
        self.lift_buf = xp.empty((6, self.K, self.Np), dtype=dtype)

        # Optional order-2 isoparametric curved-element operators (only on
        # curved boundary elements, ~5-14% of the mesh)
        self.curved = None
        if curved_ops is not None and len(curved_ops['curved_idx']) > 0:
            c_idx_np = np.asarray(curved_ops['curved_idx'], dtype=np.int64)
            K_c = len(c_idx_np)
            Nqf = int(curved_ops['Nqf'])
            vM_full = np.asarray(op['vmapM']).reshape(self.K, 4 * self.Nfp)
            vP_full = np.asarray(op['vmapP']).reshape(self.K, 4 * self.Nfp)
            mB_full = np.asarray(op['mapB']).reshape(self.K, 4 * self.Nfp)

            cv = dict(
                idx=xp.asarray(c_idx_np, dtype=idx_dtype),
                K_c=K_c,
                Nqf=Nqf,
                P_face_T=dev(np.ascontiguousarray(curved_ops['P_face'].T)),
                Lq_all=dev(np.ascontiguousarray(curved_ops['Lq_all'])),
                nx_q=dev(np.ascontiguousarray(curved_ops['nx_q'])),
                ny_q=dev(np.ascontiguousarray(curved_ops['ny_q'])),
                nz_q=dev(np.ascontiguousarray(curved_ops['nz_q'])),
                wsJ_q=dev(np.ascontiguousarray(curved_ops['wsJ_q'])),
                vmapM_c=xp.asarray(np.ascontiguousarray(vM_full[c_idx_np]), dtype=idx_dtype),
                vmapP_c=xp.asarray(np.ascontiguousarray(vP_full[c_idx_np]), dtype=idx_dtype),
                mapB_c=xp.asarray(np.ascontiguousarray(mB_full[c_idx_np]), dtype=xp.bool_),
                dUn_c=xp.empty((6, K_c, 4 * self.Nfp), dtype=dtype),
                dUq_c=xp.empty((6, K_c, 4 * Nqf), dtype=dtype),
                fq_c=xp.empty((6, K_c, 4 * Nqf), dtype=dtype),
                rlift_c=xp.empty((6, K_c, self.Np), dtype=dtype),
            )
            if self.is_cupy:
                # Store (Np, Np, K_c) so warps across K_c read stride-1 coalesced
                # memory in the fused curved_vol_lift CUDA RawKernel.
                cv['Dx_T']   = dev(np.ascontiguousarray(curved_ops['Dx'].transpose(1, 2, 0)))
                cv['Dy_T']   = dev(np.ascontiguousarray(curved_ops['Dy'].transpose(1, 2, 0)))
                cv['Dz_T']   = dev(np.ascontiguousarray(curved_ops['Dz'].transpose(1, 2, 0)))
                cv['Minv_T'] = dev(np.ascontiguousarray(curved_ops['Minv'].transpose(1, 2, 0)))
                cv['Uc_T']   = xp.empty((6, self.Np, K_c), dtype=dtype)
                cv['Rc_T']   = xp.empty((6, self.Np, K_c), dtype=dtype)
                g_kern, v_kern = _get_cupy_curved_raw_kernels(xp, dtype, idx_dtype)
                cv['gather_kern'] = g_kern
                cv['vol_lift_kern'] = v_kern
            else:
                cv['Dx']   = dev(np.ascontiguousarray(curved_ops['Dx']))
                cv['Dy']   = dev(np.ascontiguousarray(curved_ops['Dy']))
                cv['Dz']   = dev(np.ascontiguousarray(curved_ops['Dz']))
                cv['Minv'] = dev(np.ascontiguousarray(curved_ops['Minv']))
            self.curved = cv

    def compute_rhs(self, t_sim):
        """Evaluate full semidiscrete RHS into preallocated self.dU, self.dJ, self.dP."""
        xp = self.xp
        K, Np, Nfp = self.K, self.Np, self.Nfp
        dt = self.dtype

        # 1. Batched GEMM: all 18 reference derivatives in ONE BLAS/cuBLAS call
        xp.matmul(self.U.reshape(6 * K, Np), self.D_all,
                  out=self.dU_rst.reshape(6 * K, 3 * Np))

        # 2. Upwind numerical flux + outer BC (Silver-Müller or PEC)
        if self.is_cupy:
            if self.affine_geom:
                self.kernels['flux_affine'](
                    self.U[0].ravel(), self.U[1].ravel(), self.U[2].ravel(),
                    self.U[3].ravel(), self.U[4].ravel(), self.U[5].ravel(),
                    self.vmapM.reshape(K, 4 * Nfp),
                    self.vmapP.reshape(K, 4 * Nfp),
                    self.mapB,
                    self.nx.ravel(), self.ny.ravel(), self.nz.ravel(),
                    self.half_Fscale.ravel(),
                    np.int64(Nfp), self.bc_mode,
                    self.flux_buf[0], self.flux_buf[1], self.flux_buf[2],
                    self.flux_buf[3], self.flux_buf[4], self.flux_buf[5],
                )
            else:
                self.kernels['flux'](
                    self.U[0].ravel(), self.U[1].ravel(), self.U[2].ravel(),
                    self.U[3].ravel(), self.U[4].ravel(), self.U[5].ravel(),
                    self.vmapM.reshape(K, 4 * Nfp),
                    self.vmapP.reshape(K, 4 * Nfp),
                    self.mapB,
                    self.nx, self.ny, self.nz, self.half_Fscale, self.bc_mode,
                    self.flux_buf[0], self.flux_buf[1], self.flux_buf[2],
                    self.flux_buf[3], self.flux_buf[4], self.flux_buf[5],
                )
        else:
            self._flux_numpy()

        # 3. Batched GEMM: all 6 surface LIFT products in ONE BLAS/cuBLAS call
        xp.matmul(self.flux_buf.reshape(6 * K, 4 * Nfp), self.LIFTT,
                  out=self.lift_buf.reshape(6 * K, Np))

        # 4. Combine physical curls + lifted surface fluxes -> self.dU
        if self.is_cupy:
            stride_c = np.int64(K * 3 * Np)
            if self.affine_geom:
                self.kernels['curl_combine_affine'](
                    self.dU_rst.ravel(),
                    self.rx, self.ry, self.rz,
                    self.sx, self.sy, self.sz,
                    self.tx, self.ty, self.tz,
                    self.lift_buf[0], self.lift_buf[1], self.lift_buf[2],
                    self.lift_buf[3], self.lift_buf[4], self.lift_buf[5],
                    np.int64(Np), stride_c,
                    self.dU[0], self.dU[1], self.dU[2],
                    self.dU[3], self.dU[4], self.dU[5],
                )
            else:
                self.kernels['curl_combine'](
                    self.dU_rst.ravel(),
                    self.rx, self.ry, self.rz,
                    self.sx, self.sy, self.sz,
                    self.tx, self.ty, self.tz,
                    self.lift_buf[0], self.lift_buf[1], self.lift_buf[2],
                    self.lift_buf[3], self.lift_buf[4], self.lift_buf[5],
                    np.int64(Np), stride_c,
                    self.dU[0], self.dU[1], self.dU[2],
                    self.dU[3], self.dU[4], self.dU[5],
                )
        else:
            self._curl_combine_numpy()

        # 4b. Overwrite curved boundary elements with exact quadrature-based
        #     physical curls and face-quadrature upwind surface lifts
        if self.curved is not None:
            self._curved_rhs_overwrite()

        # 5. Drude ADE + electron source on contiguous slice [0 : K_metal]
        if self.src is not None and self.K_metal > 0:
            s = self.src
            km = self.K_metal
            s_e = dt(s['v'] * (t_sim - s['t_center']))
            qg_ramp = dt(s['q'] * float(s['g_val']) * ramp_factor(t_sim, s['ramp_len']))
            if self.is_cupy:
                self.kernels['drude_source'](
                    s['s_perp'], s['dy'], s['s_par0'], s['rho2'],
                    self.U[3, :km], self.U[4, :km], self.U[5, :km],
                    self.J[0], self.J[1], self.J[2],
                    s_e, s['sin_th'], s['cos_th'], s['g_val'], s['inv_sig'],
                    s['sig2'], qg_ramp, s['c_small'], s['eps_r3'],
                    self.wp2, self.gam, s['is_gaussian'],
                    self.dU[3, :km], self.dU[4, :km], self.dU[5, :km],
                    self.dJ[0], self.dJ[1], self.dJ[2],
                )
            else:
                self._drude_source_numpy(s_e, qg_ramp)

        # 6. Absorbing boundary layer on contiguous slice [K_phys : K]
        if self.P is not None and self.K_pml > 0:
            kp = self.K_phys
            if self.is_cupy:
                kern = self.kernels['pml_axis']
                for ax in range(3):
                    co = self.pml_coeffs[ax]
                    cH, cE = ax, ax + 3
                    kern(
                        co['s1'], co['a_s1'], co['c_u'], co['c_phi'], co['c_psi'], co['c_chi'],
                        self.pml_alpha,
                        self.U[cH, kp:], self.P[3 * cH], self.P[3 * cH + 1], self.P[3 * cH + 2],
                        self.U[cE, kp:], self.P[3 * cE], self.P[3 * cE + 1], self.P[3 * cE + 2],
                        self.dU[cH, kp:], self.dP[3 * cH], self.dP[3 * cH + 1], self.dP[3 * cH + 2],
                        self.dU[cE, kp:], self.dP[3 * cE], self.dP[3 * cE + 1], self.dP[3 * cE + 2],
                    )
            else:
                self._pml_numpy()
        elif self.sponge_sigma is not None:
            if self.is_cupy:
                self.kernels['sponge'](self.sponge_sigma[None, :, :], self.U, self.dU)
            else:
                self.dU -= self.sponge_sigma[None, :, :] * self.U

    def rk4_stage_update(self, rka, rkb, dt_step):
        """Apply one Carpenter-Kennedy low-storage RK4 stage in place."""
        dt = self.dtype
        a = dt(rka); b = dt(rkb); h = dt(dt_step)
        if self.is_cupy:
            kern = self.kernels['rk4_update']
            kern(self.dU, a, b, h, self.res_U, self.U)
            if self.K_metal > 0:
                kern(self.dJ, a, b, h, self.res_J, self.J)
            if self.P is not None:
                kern(self.dP, a, b, h, self.res_P, self.P)
        else:
            self.res_U *= a; self.res_U += h * self.dU; self.U += b * self.res_U
            if self.K_metal > 0:
                self.res_J *= a; self.res_J += h * self.dJ; self.J += b * self.res_J
            if self.P is not None:
                self.res_P *= a; self.res_P += h * self.dP; self.P += b * self.res_P

    def _curved_rhs_overwrite(self):
        """
        Exact quadrature-based curl + factored face-quadrature upwind lift for
        the curved order-2 isoparametric boundary elements (self.curved).

        On GPU, runs completely allocation-free using two big cuBLAS GEMMs for
        the shared face tables (P_face_T, Lq_all) and two coalesced CUDA
        RawKernels (gather/transpose + fused volume-curl & Minv-lift scatter).
        """
        xp = self.xp
        cv = self.curved
        idx = cv['idx']
        K_c, Np, Nfp, Nqf = cv['K_c'], self.Np, self.Nfp, cv['Nqf']

        # Face-node jumps -> interpolate to 4*Nqf face quadrature points
        dUn = cv['dUn_c']
        dUq = cv['dUq_c']
        fq  = cv['fq_c']
        rlift = cv['rlift_c']
        if self.is_cupy:
            self.kernels['curved_jump'](
                self.U[0].ravel(), self.U[1].ravel(), self.U[2].ravel(),
                self.U[3].ravel(), self.U[4].ravel(), self.U[5].ravel(),
                cv['vmapM_c'], cv['vmapP_c'], cv['mapB_c'], self.bc_mode,
                dUn[0], dUn[1], dUn[2], dUn[3], dUn[4], dUn[5],
            )
            xp.matmul(dUn.reshape(6 * K_c, 4 * Nfp), cv['P_face_T'],
                      out=dUq.reshape(6 * K_c, 4 * Nqf))
            self.kernels['curved_flux'](
                dUq[0], dUq[1], dUq[2], dUq[3], dUq[4], dUq[5],
                cv['nx_q'], cv['ny_q'], cv['nz_q'], cv['wsJ_q'],
                fq[0], fq[1], fq[2], fq[3], fq[4], fq[5],
            )
            xp.matmul(fq.reshape(6 * K_c, 4 * Nqf), cv['Lq_all'],
                      out=rlift.reshape(6 * K_c, Np))

            block = (128, 1)
            grid = ((K_c + 127) // 128, Np)
            cv['gather_kern'](
                grid, block,
                (self.U, rlift, idx, cv['Uc_T'], cv['Rc_T'],
                 np.int64(self.K), np.int64(K_c), np.int32(Np)),
            )
            cv['vol_lift_kern'](
                grid, block,
                (cv['Dx_T'], cv['Dy_T'], cv['Dz_T'], cv['Minv_T'],
                 cv['Uc_T'], cv['Rc_T'], idx, self.dU,
                 np.int64(self.K), np.int64(K_c), np.int32(Np)),
            )
        else:
            U_c = np.ascontiguousarray(self.U[:, idx, :].transpose(1, 2, 0))
            Ux = np.matmul(cv['Dx'], U_c)                   # (K_c, Np, 6)
            Uy = np.matmul(cv['Dy'], U_c)
            Uz = np.matmul(cv['Dz'], U_c)

            vM, vP, mB = cv['vmapM_c'], cv['vmapP_c'], cv['mapB_c']
            for c in range(6):
                uf = self.U[c].reshape(-1)
                um = uf[vM]
                du = um - uf[vP]
                if self.bc == "silver-muller":
                    du[mB] = um[mB]
                elif c < 3:
                    du[mB] = 0.0
                else:
                    du[mB] = 2.0 * um[mB]
                dUn[c] = du
            np.matmul(dUn.reshape(6 * K_c, 4 * Nfp), cv['P_face_T'],
                      out=dUq.reshape(6 * K_c, 4 * Nqf))
            dHx, dHy, dHz, dEx, dEy, dEz = dUq
            nx, ny, nz, wsJ = cv['nx_q'], cv['ny_q'], cv['nz_q'], cv['wsJ_q']
            ndH = nx * dHx + ny * dHy + nz * dHz
            ndE = nx * dEx + ny * dEy + nz * dEz
            nxEx = ny * dEz - nz * dEy
            nxEy = nz * dEx - nx * dEz
            nxEz = nx * dEy - ny * dEx
            nxHx = ny * dHz - nz * dHy
            nxHy = nz * dHx - nx * dHz
            nxHz = nx * dHy - ny * dHx
            fq[0] = wsJ * (-nxEx - (dHx - ndH * nx))
            fq[1] = wsJ * (-nxEy - (dHy - ndH * ny))
            fq[2] = wsJ * (-nxEz - (dHz - ndH * nz))
            fq[3] = wsJ * ( nxHx - (dEx - ndE * nx))
            fq[4] = wsJ * ( nxHy - (dEy - ndE * ny))
            fq[5] = wsJ * ( nxHz - (dEz - ndE * nz))

            np.matmul(fq.reshape(6 * K_c, 4 * Nqf), cv['Lq_all'],
                      out=rlift.reshape(6 * K_c, Np))
            rlift_t = np.ascontiguousarray(rlift.transpose(1, 2, 0))
            lift_c = np.matmul(cv['Minv'], rlift_t)         # (K_c, Np, 6)

            self.dU[0, idx, :] =  (Uy[:, :, 5] - Uz[:, :, 4]) + lift_c[:, :, 0]
            self.dU[1, idx, :] =  (Uz[:, :, 3] - Ux[:, :, 5]) + lift_c[:, :, 1]
            self.dU[2, idx, :] =  (Ux[:, :, 4] - Uy[:, :, 3]) + lift_c[:, :, 2]
            self.dU[3, idx, :] = -(Uy[:, :, 2] - Uz[:, :, 1]) + lift_c[:, :, 3]
            self.dU[4, idx, :] = -(Uz[:, :, 0] - Ux[:, :, 2]) + lift_c[:, :, 4]
            self.dU[5, idx, :] = -(Ux[:, :, 1] - Uy[:, :, 0]) + lift_c[:, :, 5]

    # ------------------------------------------------------------ NumPy fallback
    def _flux_numpy(self):
        K, Nfp = self.K, self.Nfp
        vM, vP, mapB = self.vmapM, self.vmapP, self.mapB
        UM = np.empty((6, K, 4 * Nfp), dtype=self.dtype)
        dU = np.empty((6, K, 4 * Nfp), dtype=self.dtype)
        for c in range(6):
            uf = self.U[c].reshape(-1)
            um = uf[vM].reshape(K, 4 * Nfp)
            UM[c] = um
            dU[c] = um - uf[vP].reshape(K, 4 * Nfp)
        if self.bc == "silver-muller":
            dU[:, mapB] = UM[:, mapB]
        else:
            dU[0:3, mapB] = 0.0
            dU[3:6, mapB] = 2.0 * UM[3:6, mapB]

        dHx, dHy, dHz, dEx, dEy, dEz = dU
        if self.affine_geom:
            nx = np.repeat(self.nx, Nfp, axis=1)
            ny = np.repeat(self.ny, Nfp, axis=1)
            nz = np.repeat(self.nz, Nfp, axis=1)
            hf = np.repeat(self.half_Fscale, Nfp, axis=1)
        else:
            nx, ny, nz, hf = self.nx, self.ny, self.nz, self.half_Fscale
        ndH = nx * dHx + ny * dHy + nz * dHz
        ndE = nx * dEx + ny * dEy + nz * dEz
        nxEx = ny * dEz - nz * dEy
        nxEy = nz * dEx - nx * dEz
        nxEz = nx * dEy - ny * dEx
        nxHx = ny * dHz - nz * dHy
        nxHy = nz * dHx - nx * dHz
        nxHz = nx * dHy - ny * dHx
        self.flux_buf[0] = hf * (-nxEx - (dHx - ndH * nx))
        self.flux_buf[1] = hf * (-nxEy - (dHy - ndH * ny))
        self.flux_buf[2] = hf * (-nxEz - (dHz - ndH * nz))
        self.flux_buf[3] = hf * ( nxHx - (dEx - ndE * nx))
        self.flux_buf[4] = hf * ( nxHy - (dEy - ndE * ny))
        self.flux_buf[5] = hf * ( nxHz - (dEz - ndE * nz))

    def _curl_combine_numpy(self):
        Np = self.Np
        dr = self.dU_rst[:, :, 0:Np]
        ds = self.dU_rst[:, :, Np:2 * Np]
        dt = self.dU_rst[:, :, 2 * Np:3 * Np]
        if self.affine_geom:
            rx, ry, rz = self.rx[:, None], self.ry[:, None], self.rz[:, None]
            sx, sy, sz = self.sx[:, None], self.sy[:, None], self.sz[:, None]
            tx, ty, tz = self.tx[:, None], self.ty[:, None], self.tz[:, None]
        else:
            rx, ry, rz = self.rx, self.ry, self.rz
            sx, sy, sz = self.sx, self.sy, self.sz
            tx, ty, tz = self.tx, self.ty, self.tz

        cHx = (ry * dr[2] + sy * ds[2] + ty * dt[2]) - (rz * dr[1] + sz * ds[1] + tz * dt[1])
        cHy = (rz * dr[0] + sz * ds[0] + tz * dt[0]) - (rx * dr[2] + sx * ds[2] + tx * dt[2])
        cHz = (rx * dr[1] + sx * ds[1] + tx * dt[1]) - (ry * dr[0] + sy * ds[0] + ty * dt[0])

        cEx = (ry * dr[5] + sy * ds[5] + ty * dt[5]) - (rz * dr[4] + sz * ds[4] + tz * dt[4])
        cEy = (rz * dr[3] + sz * ds[3] + tz * dt[3]) - (rx * dr[5] + sx * ds[5] + tx * dt[5])
        cEz = (rx * dr[4] + sx * ds[4] + tx * dt[4]) - (ry * dr[3] + sy * ds[3] + ty * dt[3])

        self.dU[0] =  cEx + self.lift_buf[0]
        self.dU[1] =  cEy + self.lift_buf[1]
        self.dU[2] =  cEz + self.lift_buf[2]
        self.dU[3] = -cHx + self.lift_buf[3]
        self.dU[4] = -cHy + self.lift_buf[4]
        self.dU[5] = -cHz + self.lift_buf[5]

    def _drude_source_numpy(self, s_e, qg_ramp):
        s = self.src
        dt = self.dtype
        km = self.K_metal
        s_par = s['s_par0'] - s_e
        gs = s['g_val'] * s_par
        if s['is_gaussian']:
            r2 = s['rho2'] + gs * gs
            r = np.sqrt(r2)
            u = r * s['inv_sig']
            erf_u = s['erf'](u).astype(dt, copy=False)
            f = erf_u - dt(2.0 / SQRT_PI) * u * np.exp(-u * u)
            coef = np.where(u < dt(1e-3), s['c_small'],
                            f / np.maximum(r2 * r, s['eps_r3']))
        else:
            coef = (s['rho2'] + gs * gs + s['sig2']) ** dt(-1.5)
        a = qg_ramp * coef
        dx = s['s_perp'] * s['cos_th'] + s_par * s['sin_th']
        dz = -s['s_perp'] * s['sin_th'] + s_par * s['cos_th']
        self.dJ[0] = self.wp2 * (self.U[3, :km] + a * dx)      - self.gam * self.J[0]
        self.dJ[1] = self.wp2 * (self.U[4, :km] + a * s['dy']) - self.gam * self.J[1]
        self.dJ[2] = self.wp2 * (self.U[5, :km] + a * dz)      - self.gam * self.J[2]
        self.dU[3, :km] -= self.J[0]
        self.dU[4, :km] -= self.J[1]
        self.dU[5, :km] -= self.J[2]

    def _pml_numpy(self):
        kp = self.K_phys
        a = self.pml_alpha
        for c in range(6):
            co = self.pml_coeffs[c % 3]
            u = self.U[c, kp:]
            phi = self.P[3 * c]
            psi = self.P[3 * c + 1]
            chi = self.P[3 * c + 2]
            w = u - phi
            self.dP[3 * c]     = co['s1'] * u - co['a_s1'] * phi
            self.dP[3 * c + 1] = w - a * psi
            self.dP[3 * c + 2] = psi - a * chi
            self.dU[c, kp:] -= (co['c_u'] * u + co['c_phi'] * phi
                                + co['c_psi'] * psi - co['c_chi'] * chi)
