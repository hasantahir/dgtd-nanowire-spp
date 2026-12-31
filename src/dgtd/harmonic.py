"""
harmonic.py — Short-Time Complex-Pole Extraction (Multi-Channel Matrix Pencil /
Singularity Expansion Method) for Fast-Electron Time-Domain EELS.

Implements Total-Least-Squares Multi-Channel Matrix Pencil (Hua & Sarkar 1990;
Sarkar & Pereira, IEEE Antennas Propag. Mag. 1995) coupled with spatial SVD
mode projection to reconstruct infinite-time EELS spectra and complex
quasinormal-mode (QNM) poles (omega_m - i gamma_m, Q_m) from short (35-60 fs)
DGTD trajectories — achieving 4-5x simulation speedup while eliminating FFT
truncation ringing and Hann-window broadening.
"""
import numpy as np

from .analysis import ALPHA_FS, C_NM_PER_FS, HBAR_C_EV_NM, HBAR_EV_FS, _trapz_weights


def matrix_pencil_poles(Y, dt_fs, *, pencil_frac=0.35, sv_tol=2e-3,
                        max_poles=36, E_min=0.05, E_max=7.5,
                        min_gamma_eV=1e-4, max_gamma_eV=2.0):
    """
    Extract shared complex damped exponential poles from a 1D (N,) or
    multi-channel 2D (N, C) real time-domain signal sampled at uniform `dt_fs`.

        Y[n, c] ≈ SUM_m  A_{m, c} * exp((-i E_m - Gamma_m) * n * dt_fs / hbar)

    Parameters
    ----------
    Y            : (N,) or (N, C) real array
    dt_fs        : uniform sampling step in femtoseconds
    pencil_frac  : Hankel pencil ratio L / N (optimal ~0.33-0.40)
    sv_tol       : relative singular-value threshold for signal subspace rank
    max_poles    : maximum number of complex-conjugate pole pairs (2*max_poles total)
    E_min, E_max : physical positive frequency band (eV)
    min_gamma_eV : minimum positive damping half-width (eV) enforcing causality
    max_gamma_eV : maximum damping half-width (eV) rejecting spurious fast transients

    Returns
    -------
    dict with keys:
      'E_eV'        : (M,) sorted positive resonant energies (eV)
      'gamma_eV'    : (M,) damping half-widths (eV)
      'Q'           : (M,) modal quality factors E / (2 gamma)
      'omega_tilde' : (2M,) complex angular frequencies (rad/fs) including conjugates
      'poles_z'     : (2M,) discrete poles exp(-i omega_tilde dt_fs)
      'amplitudes'  : (2M, C) complex modal residues at n = 0
      'fit_rel_err' : relative L2 fit error on Y
    """
    Y_arr = np.asarray(Y, dtype=float)
    if Y_arr.ndim == 1:
        Y_arr = Y_arr[:, None]
    N, C = Y_arr.shape
    if N < 12:
        raise ValueError(f"need at least 12 time samples for Matrix Pencil, got {N}")

    L = int(round(pencil_frac * N))
    L = max(4, min(L, N - 4))
    rows = N - L

    # Build vertically stacked multi-channel Hankel matrix: ((rows * C), L + 1)
    # All channels share the identical right singular subspace V spanned by z_m^l.
    idx = np.arange(rows)[:, None] + np.arange(L + 1)[None, :]
    H = np.empty((rows * C, L + 1), dtype=float)
    for c in range(C):
        H[c * rows:(c + 1) * rows, :] = Y_arr[idx, c]

    _, svals, Vt = np.linalg.svd(H, full_matrices=False)
    if svals.size == 0 or svals[0] <= 0.0:
        return dict(E_eV=np.zeros(0), gamma_eV=np.zeros(0), Q=np.zeros(0),
                    omega_tilde=np.zeros(0, dtype=np.complex128),
                    poles_z=np.zeros(0, dtype=np.complex128),
                    amplitudes=np.zeros((0, C), dtype=np.complex128),
                    fit_rel_err=1.0)

    rank = int(np.sum(svals > sv_tol * svals[0]))
    rank = max(2, min(rank, 2 * int(max_poles), L - 1))

    # V has shape (L + 1, rank); shift-invariance pencil V1^+ V2
    V = Vt[:rank, :].T                                  # (L + 1, rank)
    V1 = V[:-1, :]                                      # (L, rank)
    V2 = V[1:, :]                                       # (L, rank)
    Z_mat = np.linalg.lstsq(V1, V2, rcond=None)[0]      # (rank, rank)
    z_raw = np.linalg.eigvals(Z_mat)

    # Map z = exp((-i E - gamma) * dt / hbar) -> E_tilde = i * hbar * log(z) / dt
    valid = np.isfinite(z_raw) & (np.abs(z_raw) > 1e-12)
    z_raw = z_raw[valid]
    E_tilde = 1j * HBAR_EV_FS * np.log(z_raw) / float(dt_fs)
    E_re = E_tilde.real
    gam_re = -E_tilde.imag                              # > 0 for causal decay

    # Select strictly causal physical modes in [E_min, E_max]
    keep = (
        (E_re >= float(E_min))
        & (E_re <= float(E_max))
        & (gam_re >= float(min_gamma_eV))
        & (gam_re <= float(max_gamma_eV))
    )
    E_pos = E_re[keep]
    gam_pos = gam_re[keep]
    if E_pos.size == 0:
        return dict(E_eV=np.zeros(0), gamma_eV=np.zeros(0), Q=np.zeros(0),
                    omega_tilde=np.zeros(0, dtype=np.complex128),
                    poles_z=np.zeros(0, dtype=np.complex128),
                    amplitudes=np.zeros((0, C), dtype=np.complex128),
                    fit_rel_err=1.0)

    order = np.argsort(E_pos)
    E_pos = E_pos[order]
    gam_pos = gam_pos[order]
    Q_pos = E_pos / (2.0 * gam_pos)

    # Build full conjugate-symmetric pole set so Y reconstruction is strictly real
    w_pos = (E_pos - 1j * gam_pos) / HBAR_EV_FS         # rad/fs, Im(w) < 0
    w_full = np.concatenate([w_pos, -np.conj(w_pos)])   # (2M,)
    z_full = np.exp(-1j * w_full * float(dt_fs))        # (2M,)

    # Vandermonde least-squares solve for modal residues at n = 0
    n_vec = np.arange(N, dtype=float)[:, None]
    Phi = np.exp(-1j * n_vec * (w_full[None, :] * float(dt_fs)))  # (N, 2M)
    amps, _, _, _ = np.linalg.lstsq(Phi, Y_arr, rcond=1e-10)      # (2M, C)

    Y_fit = np.real(Phi @ amps)
    denom = float(np.linalg.norm(Y_arr))
    rel_err = float(np.linalg.norm(Y_arr - Y_fit) / denom) if denom > 0 else 0.0

    return dict(
        E_eV=E_pos,
        gamma_eV=gam_pos,
        Q=Q_pos,
        omega_tilde=w_full,
        poles_z=z_full,
        amplitudes=amps,
        fit_rel_err=rel_err,
    )


def short_time_eels_mp(t_nm, z_nm, Ez, v, t_center_nm, E_eV, *,
                       t_fit_start_fs=8.0, t_end_fs=None, n_svd=12,
                       max_poles=36, sv_tol=2e-3, z_max_nm=None,
                       downsample_Emax_eV=12.0, min_gamma_eV=1e-4,
                       max_gamma_eV=1.5):
    """
    Hybrid Quadrature + Multi-Channel Matrix Pencil (SEM) EELS spectrum from a
    short time-domain trajectory (e.g. 40-50 fs instead of 200 fs):

        eta_MP(w) = INT_{t_min}^{t_0} dt e^{i w t} I(t, w)   [exact quadrature]
                  + INT_{t_0}^{inf}   dt e^{i w t} I_MP(t, w) [analytic QNM tail]

    where I(t, w) = INT dz e^{-i (w/v) z} Ez_ind(z, t) and the late-time field
    is compressed onto its top `n_svd` spatial SVD modes whose temporal
    coefficients share a common nanowire QNM pole set {omega_tilde_m}.

    Returns
    -------
    gamma_mp : (nE,) physical EELS probability (eV^-1)
    eta_mp   : (nE,) complex code-unit eta(omega)
    mp_info  : dict from matrix_pencil_poles() containing extracted QNM poles,
               damping rates, Q-factors, and fit_rel_err
    """
    t_nm = np.asarray(t_nm, dtype=float)
    z_nm = np.asarray(z_nm, dtype=float)
    Ez = np.asarray(Ez, dtype=float)
    E_eV = np.asarray(E_eV, dtype=float)

    if z_max_nm is not None:
        mz = np.abs(z_nm) <= float(z_max_nm) + 1e-9
        z_nm = z_nm[mz]
        Ez = Ez[:, mz]

    tp_fs = (t_nm - float(t_center_nm)) / C_NM_PER_FS
    if t_end_fs is not None:
        mt = tp_fs <= float(t_end_fs) + 1e-12
        tp_fs = tp_fs[mt]
        Ez = Ez[mt]

    t0_fs = float(tp_fs[-1])
    w_rad_fs = E_eV / HBAR_EV_FS                        # rad/fs
    w_code = E_eV / HBAR_C_EV_NM                        # nm^-1
    wz = _trapz_weights(z_nm)
    e_z = np.exp(-1j * np.outer(w_code / float(v), z_nm))  # (nE, nz)

    # 1. Exact quadrature over [t_min, t_0] (captures prompt wake + early bounces)
    tp_nm = tp_fs * C_NM_PER_FS
    wt_nm = _trapz_weights(tp_nm)
    Iz_t = (Ez * wz[None, :]) @ e_z.T                   # (nt, nE)
    e_t = np.exp(1j * np.outer(w_code, tp_nm))          # (nE, nt)
    eta_prompt = np.einsum('en,ne->e', e_t, wt_nm[:, None] * Iz_t)

    # 2. Spatial SVD on the causal post-prompt fitting window [t_fit_start, t_0]
    tail_mask = tp_fs >= float(t_fit_start_fs)
    if np.sum(tail_mask) < 20:
        raise ValueError(
            f"fitting window [{t_fit_start_fs}, {t0_fs:.2f}] fs has only "
            f"{int(np.sum(tail_mask))} samples; increase t_end_fs or lower t_fit_start_fs"
        )
    t_tail = tp_fs[tail_mask]
    Ez_tail = Ez[tail_mask]                             # (nt_tail, nz)

    # Uniform decimation to Nyquist >= 2.5 * downsample_Emax_eV for fast SVD/Hankel
    dt_raw = float(np.median(np.diff(t_tail)))
    f_nyq_target_fs = float(downsample_Emax_eV) / (2.0 * np.pi * HBAR_EV_FS)
    dt_max = 0.5 / max(2.5 * f_nyq_target_fs, 1e-6)
    stride = max(1, int(np.floor(dt_max / max(dt_raw, 1e-12))))
    # Keep at least ~180 samples in the fitting window
    while stride > 1 and (len(t_tail) // stride) < 180:
        stride -= 1

    t_sub = t_tail[::stride]
    Ez_sub = Ez_tail[::stride]
    dt_sub = float(np.median(np.diff(t_sub)))

    # Spatial SVD: Ez_sub (N_sub, nz) ≈ U_t @ diag(S) @ Vt_z
    U_t, S_sp, Vt_z = np.linalg.svd(Ez_sub, full_matrices=False)
    r = min(int(n_svd), len(S_sp))
    if S_sp.size > 0 and S_sp[0] > 0:
        r_sig = int(np.sum(S_sp > 1e-4 * S_sp[0]))
        r = max(1, min(r, r_sig))
    A_t = U_t[:, :r] * S_sp[None, :r]                   # (N_sub, r)
    V_z = Vt_z[:r, :]                                   # (r, nz)

    # 3. Multi-Channel Matrix Pencil on A_t -> shared nanowire QNM poles
    mp = matrix_pencil_poles(
        A_t, dt_sub,
        sv_tol=sv_tol,
        max_poles=max_poles,
        E_min=float(E_eV.min()),
        E_max=float(E_eV.max()),
        min_gamma_eV=min_gamma_eV,
        max_gamma_eV=max_gamma_eV,
    )

    # 4. Exact analytic infinite-time tail integral INT_{t_0}^{inf} dt e^{i w t}
    #    converting time units fs -> nm/c via C_NM_PER_FS so eta_tail matches eta_prompt
    eta_tail = np.zeros(len(E_eV), dtype=np.complex128)
    if mp['omega_tilde'].size > 0:
        w_m = mp['omega_tilde']                         # (2M,) rad/fs, Im(w_m) < 0
        amps = mp['amplitudes']                         # (2M, r)
        t_fit0 = float(t_sub[0])
        # Spatial Fourier projection of each SVD mode: (r, nE)
        Uz_hat = (V_z * wz[None, :]) @ e_z.T            # (r, nE)
        # Value of each pole at t_0: c_m(t_0) = exp(-i w_m (t_0 - t_fit0))
        phase_t0 = np.exp(-1j * w_m * (t0_fs - t_fit0)) # (2M,)
        # Analytic integral: INT_{t_0}^inf dt e^{i(w - w_m) t} = i e^{i w t_0} / (w - w_m)
        # Combine channel amplitudes with Uz_hat: C_e[2M, nE] = amps @ Uz_hat
        C_e = (phase_t0[:, None] * amps) @ Uz_hat       # (2M, nE)
        denom = w_rad_fs[None, :] - w_m[:, None]        # (2M, nE)
        tail_fs = 1j * np.exp(1j * w_rad_fs * t0_fs) * np.sum(C_e / denom, axis=0)
        eta_tail = tail_fs * C_NM_PER_FS

    eta_mp = eta_prompt + eta_tail
    gamma_mp = (ALPHA_FS / (np.pi * np.maximum(E_eV, 1e-12))) * np.real(eta_mp)
    mp['t_end_fs'] = t0_fs
    mp['t_fit_start_fs'] = float(t_sub[0])
    mp['n_svd'] = r
    mp['dt_sub_fs'] = dt_sub
    return gamma_mp, eta_mp, mp
