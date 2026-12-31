"""
Tests for Short-Time Complex-Pole Extraction (Multi-Channel Matrix Pencil / SEM)
in harmonic.py.
"""
import numpy as np

from dgtd.analysis import C_NM_PER_FS, HBAR_EV_FS, eels_from_trajectory
from dgtd.harmonic import matrix_pencil_poles, short_time_eels_mp


def test_matrix_pencil_recovers_exact_complex_poles_and_Q_factors():
    """Multi-channel Matrix Pencil must recover resonant energies and Q-factors."""
    dt_fs = 0.05
    N = 400                                             # 20 fs window
    t = np.arange(N) * dt_fs

    true_modes = [
        (0.62, 0.015),                                  # (E_eV, gamma_eV) -> Q = 20.7
        (1.38, 0.025),                                  # Q = 27.6
        (2.45, 0.040),                                  # Q = 30.6
        (3.85, 0.060),                                  # Q = 32.1
    ]
    rng = np.random.default_rng(7)
    C = 4
    Y = np.zeros((N, C))
    for E_m, g_m in true_modes:
        w = E_m / HBAR_EV_FS
        gam = g_m / HBAR_EV_FS
        for c in range(C):
            amp = rng.uniform(0.5, 1.5)
            phi = rng.uniform(0.0, 2.0 * np.pi)
            Y[:, c] += amp * np.exp(-gam * t) * np.cos(w * t + phi)

    res = matrix_pencil_poles(Y, dt_fs, sv_tol=1e-5, max_poles=12, E_min=0.1, E_max=5.0)
    assert res['fit_rel_err'] < 1e-8
    assert len(res['E_eV']) == len(true_modes)
    for (E_true, g_true), E_est, g_est, Q_est in zip(
        true_modes, res['E_eV'], res['gamma_eV'], res['Q']
    ):
        np.testing.assert_allclose(E_est, E_true, rtol=1e-5)
        np.testing.assert_allclose(g_est, g_true, rtol=1e-4)
        np.testing.assert_allclose(Q_est, E_true / (2.0 * g_true), rtol=1e-4)


def test_short_time_eels_mp_beats_truncated_fft_and_matches_200fs_truth():
    """
    On a synthetic prompt-wake + multi-mode causal nanowire response,
    50 fs Matrix Pencil EELS must reproduce the 200 fs ground-truth spectrum
    far more accurately than a 50 fs truncated FFT!
    """
    t_center_fs = 15.0
    dt_fs = 0.04
    t_fs_full = np.arange(0.0, 515.0, dt_fs)            # 500 fs post-passage (exact untapered truth)
    tp_fs = t_fs_full - t_center_fs
    t_nm_full = t_fs_full * C_NM_PER_FS
    z_nm = np.linspace(-300.0, 300.0, 81)
    v = 0.4

    # Localized prompt wake at t ~ 0 + 3 sharp Fabry-Perot modes with distinct spatial profiles
    prompt = 3.0 * np.exp(-0.5 * (tp_fs / 0.25) ** 2)[:, None] * np.exp(-0.5 * (z_nm / 12.0) ** 2)[None, :]
    modes = [
        (0.32, 0.012, 1.0, np.exp(-0.5 * (z_nm / 35.0) ** 2)),
        (1.12, 0.018, 0.8, np.exp(-0.5 * (z_nm / 25.0) ** 2)),
        (2.25, 0.024, 0.6, np.exp(-0.5 * (z_nm / 18.0) ** 2)),
    ]
    Ez_full = prompt.copy()
    for E_m, g_m, amp, prof_z in modes:
        w = E_m / HBAR_EV_FS
        gam = g_m / HBAR_EV_FS
        sig_t = np.where(tp_fs >= 0.0, amp * np.exp(-gam * tp_fs) * np.cos(w * tp_fs), 0.0)
        Ez_full += np.outer(sig_t, prof_z)

    E_grid = np.linspace(0.1, 3.5, 500)
    # 500 fs untapered ground truth (negligible truncation)
    g_truth, _ = eels_from_trajectory(t_nm_full, z_nm, Ez_full, v, t_center_fs * C_NM_PER_FS,
                                      E_grid, taper_frac=0.0)

    # Truncate to ONLY 45 fs post-passage (11x shorter!)
    short = tp_fs <= 45.0
    g_fft_45, _ = eels_from_trajectory(t_nm_full[short], z_nm, Ez_full[short], v,
                                       t_center_fs * C_NM_PER_FS, E_grid, taper_frac=0.12)
    g_mp_45, _, mp_info = short_time_eels_mp(
        t_nm_full[short], z_nm, Ez_full[short], v, t_center_fs * C_NM_PER_FS, E_grid,
        t_fit_start_fs=5.0, n_svd=6, max_poles=12, sv_tol=1e-4,
    )

    err_fft = np.linalg.norm(g_fft_45 - g_truth) / np.linalg.norm(g_truth)
    err_mp = np.linalg.norm(g_mp_45 - g_truth) / np.linalg.norm(g_truth)
    assert err_mp < 5e-3, f"Matrix Pencil 45fs error too high: {err_mp:.3e}"
    assert err_mp < 0.05 * err_fft, f"MP ({err_mp:.3e}) did not crush truncated FFT ({err_fft:.3e})"
    # All 3 mode energies recovered accurately
    for E_m, g_m, _, _ in modes:
        assert np.min(np.abs(mp_info['E_eV'] - E_m)) < 2e-3
