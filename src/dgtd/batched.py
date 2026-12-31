"""
batched.py — Batched Multi-Trajectory GPU-DGTD Engine (Algorithm 1).

Evolves B independent fast-electron trajectories (varying impact position x0,
impact parameter y0, oblique angle theta_deg, velocity v, etc.) SIMULTANEOUSLY
in a single GPU pass on the shared unstructured curved-Tet10 mesh.

Memory layout:
    U, res_U, dU : (B, 6, K, Np)
    J, res_J, dJ : (B, 3, K_metal, Np)
    P, res_P, dP : (B, 18, K_pml, Np)

Why this accelerates multi-trajectory EELS scans on memory-bound GPUs:
  1. Volume differentiation and surface LIFT collapse into two large cuBLAS
     GEMMs across all 6*B*K element-components simultaneously.
  2. Static mesh connectivity (vmapM/vmapP), affine Jacobians/normals, 3D
     CFS-UPML coefficients, and curved Tet10 operator matrices (Dx, Dy, Dz,
     Minv) are read ONCE from HBM and reused in registers across up to 4
     trajectories per register tile — cutting static operator bandwidth by
     up to B x (and curved-matrix traffic by up to 4x per tile).
"""
import numpy as np

from .kernels import _get_cupy_kernels
from .source import SQRT_PI, ramp_factor

_BATCHED_RAW_KERNELS = {}


def _get_batched_raw_kernels(cp, dtype, idx_dtype):
    """Compile and cache fused multi-trajectory CUDA RawKernels."""
    t_c = "float" if np.dtype(dtype) == np.float32 else "double"
    i_c = "int" if np.dtype(idx_dtype) == np.int32 else "long long"
    key = (t_c, i_c)
    if key in _BATCHED_RAW_KERNELS:
        return _BATCHED_RAW_KERNELS[key]

    src = f"""
    extern "C" __global__
    void dgtd_batched_flux_affine(
        const {t_c}* __restrict__ U,
        const {i_c}* __restrict__ vM_arr,
        const {i_c}* __restrict__ vP_arr,
        const bool*  __restrict__ isB_arr,
        const {t_c}* __restrict__ nx_f,
        const {t_c}* __restrict__ ny_f,
        const {t_c}* __restrict__ nz_f,
        const {t_c}* __restrict__ hf_f,
        {t_c}* __restrict__ flux_buf,
        const int B,
        const long long K,
        const int Np,
        const int Nfp,
        const int bc_mode
    ) {{
        long long nface = K * (4 * Nfp);
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= nface) return;

        long long fid = idx / Nfp;
        {t_c} nx = nx_f[fid], ny = ny_f[fid], nz = nz_f[fid], hf = hf_f[fid];
        long long vM = (long long)vM_arr[idx];
        long long vP = (long long)vP_arr[idx];
        bool isB = isB_arr[idx];

        long long sU = K * Np;
        long long sB_U = 6 * sU;
        long long sB_F = 6 * nface;

        for (int b = 0; b < B; ++b) {{
            long long baseU = (long long)b * sB_U;
            {t_c} HxM = U[baseU + 0 * sU + vM];
            {t_c} HyM = U[baseU + 1 * sU + vM];
            {t_c} HzM = U[baseU + 2 * sU + vM];
            {t_c} ExM = U[baseU + 3 * sU + vM];
            {t_c} EyM = U[baseU + 4 * sU + vM];
            {t_c} EzM = U[baseU + 5 * sU + vM];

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
                dHx = HxM - U[baseU + 0 * sU + vP];
                dHy = HyM - U[baseU + 1 * sU + vP];
                dHz = HzM - U[baseU + 2 * sU + vP];
                dEx = ExM - U[baseU + 3 * sU + vP];
                dEy = EyM - U[baseU + 4 * sU + vP];
                dEz = EzM - U[baseU + 5 * sU + vP];
            }}

            {t_c} ndH = nx * dHx + ny * dHy + nz * dHz;
            {t_c} ndE = nx * dEx + ny * dEy + nz * dEz;
            {t_c} nxEx = ny * dEz - nz * dEy;
            {t_c} nxEy = nz * dEx - nx * dEz;
            {t_c} nxEz = nx * dEy - ny * dEx;
            {t_c} nxHx = ny * dHz - nz * dHy;
            {t_c} nxHy = nz * dHx - nx * dHz;
            {t_c} nxHz = nx * dHy - ny * dHx;

            long long baseF = (long long)b * sB_F + idx;
            flux_buf[baseF + 0 * nface] = hf * (-nxEx - (dHx - ndH * nx));
            flux_buf[baseF + 1 * nface] = hf * (-nxEy - (dHy - ndH * ny));
            flux_buf[baseF + 2 * nface] = hf * (-nxEz - (dHz - ndH * nz));
            flux_buf[baseF + 3 * nface] = hf * ( nxHx - (dEx - ndE * nx));
            flux_buf[baseF + 4 * nface] = hf * ( nxHy - (dEy - ndE * ny));
            flux_buf[baseF + 5 * nface] = hf * ( nxHz - (dEz - ndE * nz));
        }}
    }}

    extern "C" __global__
    void dgtd_batched_curl_affine(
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
        const int B,
        const long long K,
        const int Np
    ) {{
        long long sU = K * Np;
        long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= sU) return;

        long long k = i / Np;
        long long n = i - k * Np;
        {t_c} rx = rx_e[k], ry = ry_e[k], rz = rz_e[k];
        {t_c} sx = sx_e[k], sy = sy_e[k], sz = sz_e[k];
        {t_c} tx = tx_e[k], ty = ty_e[k], tz = tz_e[k];

        long long stride_c = K * (3 * Np);
        long long sB_rst = 6 * stride_c;
        long long sB_U = 6 * sU;
        long long b0 = k * (3 * Np) + n;
        long long b1 = b0 + Np;
        long long b2 = b0 + 2 * Np;

        for (int b = 0; b < B; ++b) {{
            long long br = (long long)b * sB_rst;
            long long bu = (long long)b * sB_U + i;

            {t_c} Hxr = dU_rst[br + 0 * stride_c + b0], Hxs = dU_rst[br + 0 * stride_c + b1], Hxt = dU_rst[br + 0 * stride_c + b2];
            {t_c} Hyr = dU_rst[br + 1 * stride_c + b0], Hys = dU_rst[br + 1 * stride_c + b1], Hyt = dU_rst[br + 1 * stride_c + b2];
            {t_c} Hzr = dU_rst[br + 2 * stride_c + b0], Hzs = dU_rst[br + 2 * stride_c + b1], Hzt = dU_rst[br + 2 * stride_c + b2];
            {t_c} Exr = dU_rst[br + 3 * stride_c + b0], Exs = dU_rst[br + 3 * stride_c + b1], Ext = dU_rst[br + 3 * stride_c + b2];
            {t_c} Eyr = dU_rst[br + 4 * stride_c + b0], Eys = dU_rst[br + 4 * stride_c + b1], Eyt = dU_rst[br + 4 * stride_c + b2];
            {t_c} Ezr = dU_rst[br + 5 * stride_c + b0], Ezs = dU_rst[br + 5 * stride_c + b1], Ezt = dU_rst[br + 5 * stride_c + b2];

            {t_c} cHx = (ry * Hzr + sy * Hzs + ty * Hzt) - (rz * Hyr + sz * Hys + tz * Hyt);
            {t_c} cHy = (rz * Hxr + sz * Hxs + tz * Hxt) - (rx * Hzr + sx * Hzs + tx * Hzt);
            {t_c} cHz = (rx * Hyr + sx * Hys + tx * Hyt) - (ry * Hxr + sy * Hxs + ty * Hxt);
            {t_c} cEx = (ry * Ezr + sy * Ezs + ty * Ezt) - (rz * Eyr + sz * Eys + tz * Eyt);
            {t_c} cEy = (rz * Exr + sz * Exs + tz * Ext) - (rx * Ezr + sx * Ezs + tx * Ezt);
            {t_c} cEz = (rx * Eyr + sx * Eys + tx * Eyt) - (ry * Exr + sy * Exs + ty * Ext);

            dU[bu + 0 * sU] =  cEx + lift_buf[bu + 0 * sU];
            dU[bu + 1 * sU] =  cEy + lift_buf[bu + 1 * sU];
            dU[bu + 2 * sU] =  cEz + lift_buf[bu + 2 * sU];
            dU[bu + 3 * sU] = -cHx + lift_buf[bu + 3 * sU];
            dU[bu + 4 * sU] = -cHy + lift_buf[bu + 4 * sU];
            dU[bu + 5 * sU] = -cHz + lift_buf[bu + 5 * sU];
        }}
    }}

    extern "C" __global__
    void dgtd_batched_curved_jump(
        const {t_c}* __restrict__ U,
        const {i_c}* __restrict__ vM_c,
        const {i_c}* __restrict__ vP_c,
        const bool*  __restrict__ isB_c,
        {t_c}* __restrict__ dUn_c,
        const int B,
        const long long K,
        const long long K_c,
        const int Np,
        const int Nfp,
        const int bc_mode
    ) {{
        long long nfc = K_c * (4 * Nfp);
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= nfc) return;

        long long vM = (long long)vM_c[idx];
        long long vP = (long long)vP_c[idx];
        bool isB = isB_c[idx];
        long long sU = K * Np;
        long long sB_U = 6 * sU;
        long long sB_F = 6 * nfc;

        for (int b = 0; b < B; ++b) {{
            long long baseU = (long long)b * sB_U;
            long long baseF = (long long)b * sB_F + idx;
            for (int c = 0; c < 6; ++c) {{
                {t_c} uM = U[baseU + c * sU + vM];
                {t_c} du;
                if (isB) {{
                    if (bc_mode == 0) du = uM;
                    else du = (c < 3) ? ({t_c})0 : (({t_c})2 * uM);
                }} else {{
                    du = uM - U[baseU + c * sU + vP];
                }}
                dUn_c[baseF + c * nfc] = du;
            }}
        }}
    }}

    extern "C" __global__
    void dgtd_batched_curved_flux(
        const {t_c}* __restrict__ dUq_c,
        const {t_c}* __restrict__ nx_q,
        const {t_c}* __restrict__ ny_q,
        const {t_c}* __restrict__ nz_q,
        const {t_c}* __restrict__ wsJ_q,
        {t_c}* __restrict__ fq_c,
        const int B,
        const long long K_c,
        const int nqf4
    ) {{
        long long nqc = K_c * nqf4;
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= nqc) return;

        {t_c} nx = nx_q[idx], ny = ny_q[idx], nz = nz_q[idx], wsJ = wsJ_q[idx];
        long long sB_Q = 6 * nqc;

        for (int b = 0; b < B; ++b) {{
            long long baseQ = (long long)b * sB_Q + idx;
            {t_c} dHx = dUq_c[baseQ + 0 * nqc];
            {t_c} dHy = dUq_c[baseQ + 1 * nqc];
            {t_c} dHz = dUq_c[baseQ + 2 * nqc];
            {t_c} dEx = dUq_c[baseQ + 3 * nqc];
            {t_c} dEy = dUq_c[baseQ + 4 * nqc];
            {t_c} dEz = dUq_c[baseQ + 5 * nqc];

            {t_c} ndH = nx * dHx + ny * dHy + nz * dHz;
            {t_c} ndE = nx * dEx + ny * dEy + nz * dEz;
            {t_c} nxEx = ny * dEz - nz * dEy;
            {t_c} nxEy = nz * dEx - nx * dEz;
            {t_c} nxEz = nx * dEy - ny * dEx;
            {t_c} nxHx = ny * dHz - nz * dHy;
            {t_c} nxHy = nz * dHx - nx * dHz;
            {t_c} nxHz = nx * dHy - ny * dHx;

            fq_c[baseQ + 0 * nqc] = wsJ * (-nxEx - (dHx - ndH * nx));
            fq_c[baseQ + 1 * nqc] = wsJ * (-nxEy - (dHy - ndH * ny));
            fq_c[baseQ + 2 * nqc] = wsJ * (-nxEz - (dHz - ndH * nz));
            fq_c[baseQ + 3 * nqc] = wsJ * ( nxHx - (dEx - ndE * nx));
            fq_c[baseQ + 4 * nqc] = wsJ * ( nxHy - (dEy - ndE * ny));
            fq_c[baseQ + 5 * nqc] = wsJ * ( nxHz - (dEz - ndE * nz));
        }}
    }}

    extern "C" __global__
    void dgtd_batched_curved_gather_transpose(
        const {t_c}* __restrict__ U,
        const {t_c}* __restrict__ rlift,
        const {i_c}* __restrict__ idx_arr,
        {t_c}* __restrict__ Uc_T,
        {t_c}* __restrict__ Rc_T,
        const int B,
        const long long K,
        const long long K_c,
        const int Np
    ) {{
        long long kc = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (kc >= K_c) return;
        int j = (int)blockIdx.y;
        long long e = (long long)idx_arr[kc];
        long long sU = K * Np;
        long long sNK = (long long)Np * K_c;
        long long sB_U = 6 * sU;
        long long sB_C = 6 * sNK;
        long long dst = (long long)j * K_c + kc;
        long long src_u = e * Np + j;
        long long src_r = kc * Np + j;

        for (int b = 0; b < B; ++b) {{
            long long bu = (long long)b * sB_U;
            long long bc = (long long)b * sB_C;
            for (int c = 0; c < 6; ++c) {{
                Uc_T[bc + c * sNK + dst] = U[bu + c * sU + src_u];
                Rc_T[bc + c * sNK + dst] = rlift[bc + c * sNK + src_r];
            }}
        }}
    }}

    extern "C" __global__
    void dgtd_batched_curved_vol_lift(
        const {t_c}* __restrict__ Dx_T,
        const {t_c}* __restrict__ Dy_T,
        const {t_c}* __restrict__ Dz_T,
        const {t_c}* __restrict__ Minv_T,
        const {t_c}* __restrict__ Uc_T,
        const {t_c}* __restrict__ Rc_T,
        const {i_c}* __restrict__ idx_arr,
        {t_c}* __restrict__ dU,
        const int B,
        const long long K,
        const long long K_c,
        const int Np
    ) {{
        long long kc = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (kc >= K_c) return;
        int i = (int)blockIdx.y;
        long long sU = K * Np;
        long long sNK = (long long)Np * K_c;
        long long sB_U = 6 * sU;
        long long sB_C = 6 * sNK;
        long long row_base = (long long)i * Np * K_c + kc;
        long long out_off = (long long)idx_arr[kc] * Np + i;

        // Process trajectories in register tiles of 4 so Dx, Dy, Dz, Minv are
        // loaded from HBM only ONCE per 4 trajectories!
        for (int b0 = 0; b0 < B; b0 += 4) {{
            int bn = (B - b0 < 4) ? (B - b0) : 4;
            {t_c} a0[4] = {{0,0,0,0}}, a1[4] = {{0,0,0,0}}, a2[4] = {{0,0,0,0}};
            {t_c} a3[4] = {{0,0,0,0}}, a4[4] = {{0,0,0,0}}, a5[4] = {{0,0,0,0}};

            for (int j = 0; j < Np; ++j) {{
                long long m_off = row_base + (long long)j * K_c;
                {t_c} dx = Dx_T[m_off];
                {t_c} dy = Dy_T[m_off];
                {t_c} dz = Dz_T[m_off];
                {t_c} mi = Minv_T[m_off];
                long long u_off = (long long)j * K_c + kc;

                for (int t = 0; t < bn; ++t) {{
                    long long bc = (long long)(b0 + t) * sB_C + u_off;
                    {t_c} Hx = Uc_T[bc + 0 * sNK];
                    {t_c} Hy = Uc_T[bc + 1 * sNK];
                    {t_c} Hz = Uc_T[bc + 2 * sNK];
                    {t_c} Ex = Uc_T[bc + 3 * sNK];
                    {t_c} Ey = Uc_T[bc + 4 * sNK];
                    {t_c} Ez = Uc_T[bc + 5 * sNK];

                    a0[t] += (dy * Ez - dz * Ey) + mi * Rc_T[bc + 0 * sNK];
                    a1[t] += (dz * Ex - dx * Ez) + mi * Rc_T[bc + 1 * sNK];
                    a2[t] += (dx * Ey - dy * Ex) + mi * Rc_T[bc + 2 * sNK];
                    a3[t] += (dz * Hy - dy * Hz) + mi * Rc_T[bc + 3 * sNK];
                    a4[t] += (dx * Hz - dz * Hx) + mi * Rc_T[bc + 4 * sNK];
                    a5[t] += (dy * Hx - dx * Hy) + mi * Rc_T[bc + 5 * sNK];
                }}
            }}

            for (int t = 0; t < bn; ++t) {{
                long long bu = (long long)(b0 + t) * sB_U + out_off;
                dU[bu + 0 * sU] = a0[t];
                dU[bu + 1 * sU] = a1[t];
                dU[bu + 2 * sU] = a2[t];
                dU[bu + 3 * sU] = a3[t];
                dU[bu + 4 * sU] = a4[t];
                dU[bu + 5 * sU] = a5[t];
            }}
        }}
    }}

    extern "C" __global__
    void dgtd_batched_drude_source(
        const {t_c}* __restrict__ xm,
        const {t_c}* __restrict__ ym,
        const {t_c}* __restrict__ zm,
        const {t_c}* __restrict__ U,
        const {t_c}* __restrict__ J,
        {t_c}* __restrict__ dU,
        {t_c}* __restrict__ dJ,
        const {t_c}* __restrict__ x0_b,
        const {t_c}* __restrict__ y0_b,
        const {t_c}* __restrict__ sin_th_b,
        const {t_c}* __restrict__ cos_th_b,
        const {t_c}* __restrict__ s_e_b,
        const {t_c}* __restrict__ g_b,
        const {t_c}* __restrict__ inv_sig_b,
        const {t_c}* __restrict__ sig2_b,
        const {t_c}* __restrict__ qg_ramp_b,
        const {t_c}* __restrict__ c_small_b,
        const int*   __restrict__ is_gauss_b,
        const {t_c} eps_r3,
        const {t_c} wp2,
        const {t_c} gam,
        const int B,
        const long long K,
        const long long K_m,
        const int Np
    ) {{
        long long sM = K_m * Np;
        long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= sM) return;

        {t_c} x = xm[i], y = ym[i], z = zm[i];
        long long sU = K * Np;
        long long sB_U = 6 * sU;
        long long sB_J = 3 * sM;

        for (int b = 0; b < B; ++b) {{
            {t_c} dx0 = x - x0_b[b];
            {t_c} dy  = y - y0_b[b];
            {t_c} sth = sin_th_b[b], cth = cos_th_b[b];
            {t_c} s_perp = dx0 * cth - z * sth;
            {t_c} s_par  = dx0 * sth + z * cth - s_e_b[b];
            {t_c} rho2   = s_perp * s_perp + dy * dy;
            {t_c} gs     = g_b[b] * s_par;

            {t_c} coef;
            if (is_gauss_b[b]) {{
                {t_c} r2 = rho2 + gs * gs;
                {t_c} r  = sqrt(r2);
                {t_c} u  = r * inv_sig_b[b];
                if (u < ({t_c})1e-3) {{
                    coef = c_small_b[b];
                }} else {{
                    {t_c} f = erf(u) - ({t_c})1.1283791670955125739 * u * exp(-u * u);
                    {t_c} r3 = r2 * r;
                    coef = f / (r3 > eps_r3 ? r3 : eps_r3);
                }}
            }} else {{
                {t_c} s = rho2 + gs * gs + sig2_b[b];
                coef = ({t_c})1 / (s * sqrt(s));
            }}
            {t_c} a = qg_ramp_b[b] * coef;
            {t_c} dx = s_perp * cth + s_par * sth;
            {t_c} dz = -s_perp * sth + s_par * cth;

            long long bu = (long long)b * sB_U + i;
            long long bj = (long long)b * sB_J + i;
            {t_c} Jx = J[bj + 0 * sM], Jy = J[bj + 1 * sM], Jz = J[bj + 2 * sM];
            dJ[bj + 0 * sM] = wp2 * (U[bu + 3 * sU] + a * dx) - gam * Jx;
            dJ[bj + 1 * sM] = wp2 * (U[bu + 4 * sU] + a * dy) - gam * Jy;
            dJ[bj + 2 * sM] = wp2 * (U[bu + 5 * sU] + a * dz) - gam * Jz;
            dU[bu + 3 * sU] -= Jx;
            dU[bu + 4 * sU] -= Jy;
            dU[bu + 5 * sU] -= Jz;
        }}
    }}

    extern "C" __global__
    void dgtd_batched_pml_axis(
        const {t_c}* __restrict__ s1_a,
        const {t_c}* __restrict__ a_s1_a,
        const {t_c}* __restrict__ c_u_a,
        const {t_c}* __restrict__ c_phi_a,
        const {t_c}* __restrict__ c_psi_a,
        const {t_c}* __restrict__ c_chi_a,
        const {t_c}* __restrict__ U,
        const {t_c}* __restrict__ P,
        {t_c}* __restrict__ dU,
        {t_c}* __restrict__ dP,
        const {t_c} alpha,
        const int ax,
        const int B,
        const long long K,
        const long long K_phys,
        const long long K_pml,
        const int Np
    ) {{
        long long sP = K_pml * Np;
        long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= sP) return;

        {t_c} s1 = s1_a[i], a_s1 = a_s1_a[i], c_u = c_u_a[i];
        {t_c} c_phi = c_phi_a[i], c_psi = c_psi_a[i], c_chi = c_chi_a[i];

        long long sU = K * Np;
        long long sB_U = 6 * sU;
        long long sB_P = 18 * sP;
        long long u_off = K_phys * Np + i;
        int cH = ax, cE = ax + 3;

        for (int b = 0; b < B; ++b) {{
            long long bu = (long long)b * sB_U + u_off;
            long long bp = (long long)b * sB_P + i;

            {t_c} uH = U[bu + cH * sU];
            {t_c} phiH = P[bp + (3 * cH) * sP];
            {t_c} psiH = P[bp + (3 * cH + 1) * sP];
            {t_c} chiH = P[bp + (3 * cH + 2) * sP];
            {t_c} wH = uH - phiH;
            dP[bp + (3 * cH) * sP]     = s1 * uH - a_s1 * phiH;
            dP[bp + (3 * cH + 1) * sP] = wH - alpha * psiH;
            dP[bp + (3 * cH + 2) * sP] = psiH - alpha * chiH;
            dU[bu + cH * sU] -= (c_u * uH + c_phi * phiH + c_psi * psiH - c_chi * chiH);

            {t_c} uE = U[bu + cE * sU];
            {t_c} phiE = P[bp + (3 * cE) * sP];
            {t_c} psiE = P[bp + (3 * cE + 1) * sP];
            {t_c} chiE = P[bp + (3 * cE + 2) * sP];
            {t_c} wE = uE - phiE;
            dP[bp + (3 * cE) * sP]     = s1 * uE - a_s1 * phiE;
            dP[bp + (3 * cE + 1) * sP] = wE - alpha * psiE;
            dP[bp + (3 * cE + 2) * sP] = psiE - alpha * chiE;
            dU[bu + cE * sU] -= (c_u * uE + c_phi * phiE + c_psi * psiE - c_chi * chiE);
        }}
    }}
    """

    names = [
        "dgtd_batched_flux_affine",
        "dgtd_batched_curl_affine",
        "dgtd_batched_curved_jump",
        "dgtd_batched_curved_flux",
        "dgtd_batched_curved_gather_transpose",
        "dgtd_batched_curved_vol_lift",
        "dgtd_batched_drude_source",
        "dgtd_batched_pml_axis",
    ]
    out = {name: cp.RawKernel(src, name) for name in names}
    _BATCHED_RAW_KERNELS[key] = out
    return out


class BatchedDGTDWorkspace:
    """
    Batched multi-trajectory DGTD workspace evolving B independent electron
    trajectories simultaneously on a shared straight or curved Tet10 mesh.
    Supports both fused CuPy/CUDA execution and exact NumPy CPU fallback.
    """

    def __init__(self, op, *, B, K_metal, K_phys, wp2, gamma,
                 bc="silver-muller", absorber="pml",
                 pml_coeffs=None, pml_alpha=5e-4, sponge_sigma=None,
                 metal_coords=None, src_list=None, curved_ops=None,
                 xp=np, dtype=np.float64):
        self.xp = xp
        self.dtype = dtype
        self.is_cupy = (xp.__name__ == "cupy")
        self.B = int(B)
        self.K = int(op['K'])
        self.Np = int(op['Np'])
        self.Nfp = int(op['Nfp'])
        self.K_metal = int(K_metal)
        self.K_phys = int(K_phys)
        self.K_pml = int(self.K - K_phys)
        self.bc = bc
        self.bc_mode = np.int32(0 if bc == "silver-muller" else 1)
        self.absorber = absorber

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

        # Compact affine geometry (element-constant metrics, face-constant normals)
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

        self.wp2 = dtype(wp2)
        self.gam = dtype(gamma)
        self.eps_r3 = dtype(1e-30 if dtype == np.float32 else 1e-300)

        # Batched Drude + per-trajectory source parameters
        self.src_list = src_list
        self.metal_coords = None
        if src_list is not None and self.K_metal > 0:
            if len(src_list) != self.B:
                raise ValueError(f"src_list length {len(src_list)} != B={self.B}")
            xm, ym, zm = metal_coords
            self.metal_coords = (dev(np.ascontiguousarray(xm)),
                                 dev(np.ascontiguousarray(ym)),
                                 dev(np.ascontiguousarray(zm)))
            self._src_x0 = dev(np.array([s['x0'] for s in src_list], dtype=dtype))
            self._src_y0 = dev(np.array([s['y0'] for s in src_list], dtype=dtype))
            ths = np.deg2rad(np.array([s.get('theta_deg', 0.0) for s in src_list], dtype=float))
            self._src_sin = dev(np.sin(ths).astype(dtype))
            self._src_cos = dev(np.cos(ths).astype(dtype))
            vs = np.array([s['v'] for s in src_list], dtype=float)
            gs = 1.0 / np.sqrt(1.0 - vs * vs)
            sigs = np.array([s['sigma'] for s in src_list], dtype=float)
            self._src_v = vs
            self._src_q = np.array([s['q'] for s in src_list], dtype=float)
            self._src_tc = np.array([s['t_center'] for s in src_list], dtype=float)
            self._src_ramp = np.array([s['ramp_len'] for s in src_list], dtype=float)
            self._src_g_host = gs
            self._src_g = dev(gs.astype(dtype))
            self._src_inv_sig = dev((1.0 / sigs).astype(dtype))
            self._src_sig2 = dev((sigs * sigs).astype(dtype))
            self._src_c_small = dev((4.0 / (3.0 * SQRT_PI * sigs ** 3)).astype(dtype))
            self._src_is_gauss = xp.asarray(
                np.array([1 if s.get('profile', 'gaussian') == 'gaussian' else 0
                          for s in src_list], dtype=np.int32)
            )
            self._src_erf = src_list[0].get('erf')
            self._s_e_buf = xp.empty(self.B, dtype=dtype)
            self._qg_buf = xp.empty(self.B, dtype=dtype)

        self.pml_coeffs = pml_coeffs
        self.pml_alpha = dtype(pml_alpha)
        self.sponge_sigma = dev(sponge_sigma) if sponge_sigma is not None else None

        # Stacked batched state arrays (ZERO per-stage allocations)
        self.U     = xp.zeros((self.B, 6, self.K, self.Np), dtype=dtype)
        self.res_U = xp.zeros((self.B, 6, self.K, self.Np), dtype=dtype)
        self.dU    = xp.zeros((self.B, 6, self.K, self.Np), dtype=dtype)

        self.J     = xp.zeros((self.B, 3, self.K_metal, self.Np), dtype=dtype)
        self.res_J = xp.zeros((self.B, 3, self.K_metal, self.Np), dtype=dtype)
        self.dJ    = xp.zeros((self.B, 3, self.K_metal, self.Np), dtype=dtype)

        if absorber == "pml" and self.K_pml > 0:
            self.P     = xp.zeros((self.B, 18, self.K_pml, self.Np), dtype=dtype)
            self.res_P = xp.zeros((self.B, 18, self.K_pml, self.Np), dtype=dtype)
            self.dP    = xp.zeros((self.B, 18, self.K_pml, self.Np), dtype=dtype)
        else:
            self.P = self.res_P = self.dP = None

        self.dU_rst   = xp.empty((self.B, 6, self.K, 3 * self.Np), dtype=dtype)
        self.flux_buf = xp.empty((self.B, 6, self.K, 4 * self.Nfp), dtype=dtype)
        self.lift_buf = xp.empty((self.B, 6, self.K, self.Np), dtype=dtype)

        # Curved Tet10 operators (shared across all B trajectories!)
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
                dUn_c=xp.empty((self.B, 6, K_c, 4 * self.Nfp), dtype=dtype),
                dUq_c=xp.empty((self.B, 6, K_c, 4 * Nqf), dtype=dtype),
                fq_c=xp.empty((self.B, 6, K_c, 4 * Nqf), dtype=dtype),
                rlift_c=xp.empty((self.B, 6, K_c, self.Np), dtype=dtype),
            )
            if self.is_cupy:
                cv['Dx_T']   = dev(np.ascontiguousarray(curved_ops['Dx'].transpose(1, 2, 0)))
                cv['Dy_T']   = dev(np.ascontiguousarray(curved_ops['Dy'].transpose(1, 2, 0)))
                cv['Dz_T']   = dev(np.ascontiguousarray(curved_ops['Dz'].transpose(1, 2, 0)))
                cv['Minv_T'] = dev(np.ascontiguousarray(curved_ops['Minv'].transpose(1, 2, 0)))
                cv['Uc_T']   = xp.empty((self.B, 6, self.Np, K_c), dtype=dtype)
                cv['Rc_T']   = xp.empty((self.B, 6, self.Np, K_c), dtype=dtype)
            else:
                cv['Dx']   = dev(np.ascontiguousarray(curved_ops['Dx']))
                cv['Dy']   = dev(np.ascontiguousarray(curved_ops['Dy']))
                cv['Dz']   = dev(np.ascontiguousarray(curved_ops['Dz']))
                cv['Minv'] = dev(np.ascontiguousarray(curved_ops['Minv']))
            self.curved = cv

        if self.is_cupy:
            self.ew_kernels = _get_cupy_kernels(xp)
            self.raw_kernels = _get_batched_raw_kernels(xp, dtype, idx_dtype)
        else:
            self.ew_kernels = None
            self.raw_kernels = None

    def compute_rhs(self, t_sim):
        xp = self.xp
        B, K, Np, Nfp = self.B, self.K, self.Np, self.Nfp
        dt = self.dtype

        # 1. Batched volume reference derivatives: ONE big GEMM across all B trajectories
        xp.matmul(self.U.reshape(6 * B * K, Np), self.D_all,
                  out=self.dU_rst.reshape(6 * B * K, 3 * Np))

        # 2. Upwind numerical flux (static maps/normals loaded ONCE across B)
        if self.is_cupy:
            nface = K * 4 * Nfp
            threads = 256
            blocks = (nface + threads - 1) // threads
            self.raw_kernels['dgtd_batched_flux_affine'](
                (blocks,), (threads,),
                (self.U, self.vmapM, self.vmapP, self.mapB,
                 self.nx, self.ny, self.nz, self.half_Fscale,
                 self.flux_buf,
                 np.int32(B), np.int64(K), np.int32(Np), np.int32(Nfp), self.bc_mode),
            )
        else:
            self._flux_numpy()

        # 3. Batched surface LIFT: ONE big GEMM across all B trajectories
        xp.matmul(self.flux_buf.reshape(6 * B * K, 4 * Nfp), self.LIFTT,
                  out=self.lift_buf.reshape(6 * B * K, Np))

        # 4. Physical curl + lift (affine metrics loaded ONCE across B)
        if self.is_cupy:
            sU = K * Np
            threads = 256
            blocks = (sU + threads - 1) // threads
            self.raw_kernels['dgtd_batched_curl_affine'](
                (blocks,), (threads,),
                (self.dU_rst,
                 self.rx, self.ry, self.rz,
                 self.sx, self.sy, self.sz,
                 self.tx, self.ty, self.tz,
                 self.lift_buf, self.dU,
                 np.int32(B), np.int64(K), np.int32(Np)),
            )
        else:
            self._curl_numpy()

        # 4b. Curved Tet10 overwrite (shared Dx, Dy, Dz, Minv loaded ONCE per 4-traj tile!)
        if self.curved is not None:
            self._curved_rhs_overwrite()

        # 5. Batched Drude ADE + per-trajectory electron sources
        if self.src_list is not None and self.K_metal > 0:
            s_e_host = (self._src_v * (t_sim - self._src_tc)).astype(dt)
            ramps = np.array([ramp_factor(t_sim, rl) for rl in self._src_ramp], dtype=float)
            qg_host = (self._src_q * self._src_g_host * ramps).astype(dt)
            if self.is_cupy:
                self._s_e_buf.set(s_e_host)
                self._qg_buf.set(qg_host)
                sM = self.K_metal * Np
                threads = 256
                blocks = (sM + threads - 1) // threads
                xm, ym, zm = self.metal_coords
                self.raw_kernels['dgtd_batched_drude_source'](
                    (blocks,), (threads,),
                    (xm, ym, zm, self.U, self.J, self.dU, self.dJ,
                     self._src_x0, self._src_y0, self._src_sin, self._src_cos,
                     self._s_e_buf, self._src_g, self._src_inv_sig, self._src_sig2,
                     self._qg_buf, self._src_c_small, self._src_is_gauss,
                     self.eps_r3, self.wp2, self.gam,
                     np.int32(B), np.int64(K), np.int64(self.K_metal), np.int32(Np)),
                )
            else:
                self._drude_source_numpy(s_e_host, qg_host)

        # 6. Batched 3D CFS-UPML (PML coeffs loaded ONCE across B)
        if self.P is not None and self.K_pml > 0:
            if self.is_cupy:
                sP = self.K_pml * Np
                threads = 256
                blocks = (sP + threads - 1) // threads
                kern = self.raw_kernels['dgtd_batched_pml_axis']
                for ax in range(3):
                    co = self.pml_coeffs[ax]
                    kern(
                        (blocks,), (threads,),
                        (co['s1'], co['a_s1'], co['c_u'], co['c_phi'], co['c_psi'], co['c_chi'],
                         self.U, self.P, self.dU, self.dP,
                         self.pml_alpha, np.int32(ax), np.int32(B),
                         np.int64(K), np.int64(self.K_phys), np.int64(self.K_pml), np.int32(Np)),
                    )
            else:
                self._pml_numpy()
        elif self.sponge_sigma is not None:
            if self.is_cupy:
                self.ew_kernels['sponge'](self.sponge_sigma[None, None, :, :], self.U, self.dU)
            else:
                self.dU -= self.sponge_sigma[None, None, :, :] * self.U

    def rk4_stage_update(self, rka, rkb, dt_step):
        dt = self.dtype
        a = dt(rka); b = dt(rkb); h = dt(dt_step)
        if self.is_cupy:
            kern = self.ew_kernels['rk4_update']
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
        xp = self.xp
        cv = self.curved
        B, K, Np, Nfp = self.B, self.K, self.Np, self.Nfp
        K_c, Nqf = cv['K_c'], cv['Nqf']
        dUn, dUq, fq, rlift = cv['dUn_c'], cv['dUq_c'], cv['fq_c'], cv['rlift_c']

        if self.is_cupy:
            nfc = K_c * 4 * Nfp
            self.raw_kernels['dgtd_batched_curved_jump'](
                ((nfc + 255) // 256,), (256,),
                (self.U, cv['vmapM_c'], cv['vmapP_c'], cv['mapB_c'], dUn,
                 np.int32(B), np.int64(K), np.int64(K_c), np.int32(Np), np.int32(Nfp), self.bc_mode),
            )
            xp.matmul(dUn.reshape(6 * B * K_c, 4 * Nfp), cv['P_face_T'],
                      out=dUq.reshape(6 * B * K_c, 4 * Nqf))
            nqc = K_c * 4 * Nqf
            self.raw_kernels['dgtd_batched_curved_flux'](
                ((nqc + 255) // 256,), (256,),
                (dUq, cv['nx_q'], cv['ny_q'], cv['nz_q'], cv['wsJ_q'], fq,
                 np.int32(B), np.int64(K_c), np.int32(4 * Nqf)),
            )
            xp.matmul(fq.reshape(6 * B * K_c, 4 * Nqf), cv['Lq_all'],
                      out=rlift.reshape(6 * B * K_c, Np))

            grid = ((K_c + 127) // 128, Np)
            block = (128, 1)
            self.raw_kernels['dgtd_batched_curved_gather_transpose'](
                grid, block,
                (self.U, rlift, cv['idx'], cv['Uc_T'], cv['Rc_T'],
                 np.int32(B), np.int64(K), np.int64(K_c), np.int32(Np)),
            )
            self.raw_kernels['dgtd_batched_curved_vol_lift'](
                grid, block,
                (cv['Dx_T'], cv['Dy_T'], cv['Dz_T'], cv['Minv_T'],
                 cv['Uc_T'], cv['Rc_T'], cv['idx'], self.dU,
                 np.int32(B), np.int64(K), np.int64(K_c), np.int32(Np)),
            )
        else:
            idx = cv['idx']
            vM, vP, mB = cv['vmapM_c'], cv['vmapP_c'], cv['mapB_c']
            for b in range(B):
                U_c = np.ascontiguousarray(self.U[b][:, idx, :].transpose(1, 2, 0))
                Ux = np.matmul(cv['Dx'], U_c)
                Uy = np.matmul(cv['Dy'], U_c)
                Uz = np.matmul(cv['Dz'], U_c)
                for c in range(6):
                    uf = self.U[b, c].reshape(-1)
                    um = uf[vM]
                    du = um - uf[vP]
                    if self.bc == "silver-muller":
                        du[mB] = um[mB]
                    elif c < 3:
                        du[mB] = 0.0
                    else:
                        du[mB] = 2.0 * um[mB]
                    dUn[b, c] = du
                np.matmul(dUn[b].reshape(6 * K_c, 4 * Nfp), cv['P_face_T'],
                          out=dUq[b].reshape(6 * K_c, 4 * Nqf))
                dHx, dHy, dHz, dEx, dEy, dEz = dUq[b]
                nx, ny, nz, wsJ = cv['nx_q'], cv['ny_q'], cv['nz_q'], cv['wsJ_q']
                ndH = nx * dHx + ny * dHy + nz * dHz
                ndE = nx * dEx + ny * dEy + nz * dEz
                nxEx = ny * dEz - nz * dEy; nxEy = nz * dEx - nx * dEz; nxEz = nx * dEy - ny * dEx
                nxHx = ny * dHz - nz * dHy; nxHy = nz * dHx - nx * dHz; nxHz = nx * dHy - ny * dHx
                fq[b, 0] = wsJ * (-nxEx - (dHx - ndH * nx))
                fq[b, 1] = wsJ * (-nxEy - (dHy - ndH * ny))
                fq[b, 2] = wsJ * (-nxEz - (dHz - ndH * nz))
                fq[b, 3] = wsJ * ( nxHx - (dEx - ndE * nx))
                fq[b, 4] = wsJ * ( nxHy - (dEy - ndE * ny))
                fq[b, 5] = wsJ * ( nxHz - (dEz - ndE * nz))
                np.matmul(fq[b].reshape(6 * K_c, 4 * Nqf), cv['Lq_all'],
                          out=rlift[b].reshape(6 * K_c, Np))
                lift_c = np.matmul(cv['Minv'], np.ascontiguousarray(rlift[b].transpose(1, 2, 0)))
                self.dU[b, 0, idx, :] =  (Uy[:, :, 5] - Uz[:, :, 4]) + lift_c[:, :, 0]
                self.dU[b, 1, idx, :] =  (Uz[:, :, 3] - Ux[:, :, 5]) + lift_c[:, :, 1]
                self.dU[b, 2, idx, :] =  (Ux[:, :, 4] - Uy[:, :, 3]) + lift_c[:, :, 2]
                self.dU[b, 3, idx, :] = -(Uy[:, :, 2] - Uz[:, :, 1]) + lift_c[:, :, 3]
                self.dU[b, 4, idx, :] = -(Uz[:, :, 0] - Ux[:, :, 2]) + lift_c[:, :, 4]
                self.dU[b, 5, idx, :] = -(Ux[:, :, 1] - Uy[:, :, 0]) + lift_c[:, :, 5]

    # ------------------------------------------------------------ NumPy fallback
    def _flux_numpy(self):
        K, Nfp = self.K, self.Nfp
        vM, vP, mapB = self.vmapM, self.vmapP, self.mapB
        nx = np.repeat(self.nx, Nfp, axis=1)
        ny = np.repeat(self.ny, Nfp, axis=1)
        nz = np.repeat(self.nz, Nfp, axis=1)
        hf = np.repeat(self.half_Fscale, Nfp, axis=1)
        for b in range(self.B):
            UM = np.empty((6, K, 4 * Nfp), dtype=self.dtype)
            dU = np.empty((6, K, 4 * Nfp), dtype=self.dtype)
            for c in range(6):
                uf = self.U[b, c].reshape(-1)
                um = uf[vM].reshape(K, 4 * Nfp)
                UM[c] = um
                dU[c] = um - uf[vP].reshape(K, 4 * Nfp)
            if self.bc == "silver-muller":
                dU[:, mapB] = UM[:, mapB]
            else:
                dU[0:3, mapB] = 0.0
                dU[3:6, mapB] = 2.0 * UM[3:6, mapB]
            dHx, dHy, dHz, dEx, dEy, dEz = dU
            ndH = nx * dHx + ny * dHy + nz * dHz
            ndE = nx * dEx + ny * dEy + nz * dEz
            nxEx = ny * dEz - nz * dEy; nxEy = nz * dEx - nx * dEz; nxEz = nx * dEy - ny * dEx
            nxHx = ny * dHz - nz * dHy; nxHy = nz * dHx - nx * dHz; nxHz = nx * dHy - ny * dHx
            self.flux_buf[b, 0] = hf * (-nxEx - (dHx - ndH * nx))
            self.flux_buf[b, 1] = hf * (-nxEy - (dHy - ndH * ny))
            self.flux_buf[b, 2] = hf * (-nxEz - (dHz - ndH * nz))
            self.flux_buf[b, 3] = hf * ( nxHx - (dEx - ndE * nx))
            self.flux_buf[b, 4] = hf * ( nxHy - (dEy - ndE * ny))
            self.flux_buf[b, 5] = hf * ( nxHz - (dEz - ndE * nz))

    def _curl_numpy(self):
        Np = self.Np
        rx, ry, rz = self.rx[:, None], self.ry[:, None], self.rz[:, None]
        sx, sy, sz = self.sx[:, None], self.sy[:, None], self.sz[:, None]
        tx, ty, tz = self.tx[:, None], self.ty[:, None], self.tz[:, None]
        for b in range(self.B):
            dr = self.dU_rst[b, :, :, 0:Np]
            ds = self.dU_rst[b, :, :, Np:2 * Np]
            dt = self.dU_rst[b, :, :, 2 * Np:3 * Np]
            cHx = (ry * dr[2] + sy * ds[2] + ty * dt[2]) - (rz * dr[1] + sz * ds[1] + tz * dt[1])
            cHy = (rz * dr[0] + sz * ds[0] + tz * dt[0]) - (rx * dr[2] + sx * ds[2] + tx * dt[2])
            cHz = (rx * dr[1] + sx * ds[1] + tx * dt[1]) - (ry * dr[0] + sy * ds[0] + ty * dt[0])
            cEx = (ry * dr[5] + sy * ds[5] + ty * dt[5]) - (rz * dr[4] + sz * ds[4] + tz * dt[4])
            cEy = (rz * dr[3] + sz * ds[3] + tz * dt[3]) - (rx * dr[5] + sx * ds[5] + tx * dt[5])
            cEz = (rx * dr[4] + sx * ds[4] + tx * dt[4]) - (ry * dr[3] + sy * ds[3] + ty * dt[3])
            self.dU[b, 0] =  cEx + self.lift_buf[b, 0]
            self.dU[b, 1] =  cEy + self.lift_buf[b, 1]
            self.dU[b, 2] =  cEz + self.lift_buf[b, 2]
            self.dU[b, 3] = -cHx + self.lift_buf[b, 3]
            self.dU[b, 4] = -cHy + self.lift_buf[b, 4]
            self.dU[b, 5] = -cHz + self.lift_buf[b, 5]

    def _drude_source_numpy(self, s_e_host, qg_host):
        dt = self.dtype
        km = self.K_metal
        xm, ym, zm = self.metal_coords
        erf_fn = self._src_erf
        if erf_fn is None:
            from scipy.special import erf as erf_fn
        for b in range(self.B):
            dx0 = xm - self._src_x0[b]
            dy = ym - self._src_y0[b]
            sth, cth = self._src_sin[b], self._src_cos[b]
            s_perp = dx0 * cth - zm * sth
            s_par = dx0 * sth + zm * cth - s_e_host[b]
            rho2 = s_perp * s_perp + dy * dy
            gs = self._src_g[b] * s_par
            if self._src_is_gauss[b]:
                r2 = rho2 + gs * gs
                r = np.sqrt(r2)
                u = r * self._src_inv_sig[b]
                erf_u = erf_fn(u).astype(dt, copy=False)
                f = erf_u - dt(2.0 / SQRT_PI) * u * np.exp(-u * u)
                coef = np.where(u < dt(1e-3), self._src_c_small[b],
                                f / np.maximum(r2 * r, self.eps_r3))
            else:
                coef = (rho2 + gs * gs + self._src_sig2[b]) ** dt(-1.5)
            a = qg_host[b] * coef
            dx = s_perp * cth + s_par * sth
            dz = -s_perp * sth + s_par * cth
            self.dJ[b, 0] = self.wp2 * (self.U[b, 3, :km] + a * dx) - self.gam * self.J[b, 0]
            self.dJ[b, 1] = self.wp2 * (self.U[b, 4, :km] + a * dy) - self.gam * self.J[b, 1]
            self.dJ[b, 2] = self.wp2 * (self.U[b, 5, :km] + a * dz) - self.gam * self.J[b, 2]
            self.dU[b, 3, :km] -= self.J[b, 0]
            self.dU[b, 4, :km] -= self.J[b, 1]
            self.dU[b, 5, :km] -= self.J[b, 2]

    def _pml_numpy(self):
        kp = self.K_phys
        a = self.pml_alpha
        for b in range(self.B):
            for c in range(6):
                co = self.pml_coeffs[c % 3]
                u = self.U[b, c, kp:]
                phi = self.P[b, 3 * c]
                psi = self.P[b, 3 * c + 1]
                chi = self.P[b, 3 * c + 2]
                w = u - phi
                self.dP[b, 3 * c]     = co['s1'] * u - co['a_s1'] * phi
                self.dP[b, 3 * c + 1] = w - a * psi
                self.dP[b, 3 * c + 2] = psi - a * chi
                self.dU[b, c, kp:] -= (co['c_u'] * u + co['c_phi'] * phi
                                       + co['c_psi'] * psi - co['c_chi'] * chi)
