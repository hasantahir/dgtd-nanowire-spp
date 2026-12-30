"""
Tests for physical EELS, analytical cylinder dispersion (SI Eq. S1),
return / round-trip time (Paper Eq. 8), excitation amplitude |eta_r~(x0, t)|,
and multi-trajectory scan analysis (analysis.py & postprocess.py).
"""
import json
import numpy as np

from dgtd.analysis import (
    ALPHA_FS,
    C_NM_PER_FS,
    HBAR_C_EV_NM,
    HBAR_EV_FS,
    WP_AG_EV,
    analyse_scan,
    cylinder_dispersion,
    eels_from_trajectory,
    excitation_amplitude_time,
    field_at_electron,
    return_time,
    round_trip_time,
    spatial_dispersion,
    standing_wave_model,
)
from dgtd.postprocess import eels_spectrum


def test_cylinder_dispersion_matches_paper_limits():
    """
    Infinite Drude silver cylinder (SI Eq. S1):
      * R = 15 nm: fundamental n=0 mode group velocity ~0.5c, high-k -> 1/sqrt(2)
      * R = 30 nm: faster group velocity (~0.6-0.7c) than R = 15 nm
      * n = 1 azimuthal mode sits above n = 0 and below 1/sqrt(2)
    """
    ks = np.linspace(0.15, 1.5, 40)
    w15 = cylinder_dispersion(15.0, ks, n=0)
    w30 = cylinder_dispersion(30.0, ks, n=0)
    assert np.all(np.isfinite(w15)) and np.all(np.isfinite(w30))
    # Thicker wire sits closer to light line -> higher frequency at same k
    assert np.all(w30 > w15)
    # High-k limit approaches unscreened surface plasmon 1/sqrt(2)
    w_inf = cylinder_dispersion(15.0, [20.0], n=0)[0]
    assert abs(w_inf - 1.0 / np.sqrt(2.0)) < 0.02
    # Higher-order n=1 azimuthal branch lies above n=0 and below 1/sqrt(2)
    w1 = cylinder_dispersion(15.0, [1.0, 1.5], n=1)
    assert np.all(np.isfinite(w1))
    assert np.all(w1 > cylinder_dispersion(15.0, [1.0, 1.5], n=0))
    assert np.all(w1 < 1.0 / np.sqrt(2.0))


def test_return_time_and_round_trip_match_paper_fig2():
    """Paper Fig. 2(b), (h), (i): x0 = 0.36 um, L = 1.2 um, v = 0.4c, vG = 0.5c."""
    t_arr, t1, t2 = return_time(360.0, 1200.0, v=0.4, vg=0.5, delta_fs=1.0)
    # Paper Eq. (8): t1 = 240nm / (0.5c) = 1.60 fs, arrival ~ 4.5-4.6 fs
    assert abs(t1 - 1.601) < 0.02
    assert 4.4 <= t_arr <= 4.7
    # Exact Pythagorean equation check: v^2 (t1 + t2 + delta)^2 + (t1*vg)^2 == t2^2
    lhs = (0.4 * (t1 + t2 + 1.0)) ** 2 + (t1 * 0.5) ** 2
    rhs = t2 ** 2
    np.testing.assert_allclose(lhs, rhs, rtol=1e-12)
    # Round-trip at wire center x0 = 0: 2 * 600 nm / (0.5c) = 8.0 fs
    assert abs(round_trip_time(0.0, 1200.0, 0.5) - 8.006) < 0.02


def test_eels_exact_physical_normalization_and_positivity():
    """
    Analytic check of eels_from_trajectory:
    For a causal damped-cosine response localised at z = 0:
        Ez(t, z) = A * delta_w(z) * theta(t) * exp(-gamma t) * cos(w0 t)
    whose time FT has Re[E(w0)] = A / (2 gamma),
    Gamma_EELS(E0) MUST equal (alpha_fs / (pi E0)) * (A / (2 gamma)).
    """
    E0 = 2.0                                        # eV
    w0 = E0 / HBAR_C_EV_NM                          # nm^-1
    gam = 0.05 / HBAR_C_EV_NM                       # nm^-1
    t_center = 100.0                                # nm/c
    t_nm = np.linspace(0.0, 40000.0, 40001)         # ~133 fs
    tp = t_nm - t_center
    z_nm = np.linspace(-50.0, 50.0, 201)
    # Narrow Gaussian in z with unit integral (sigma_z = 2 nm)
    sig_z = 2.0
    gz = np.exp(-0.5 * (z_nm / sig_z) ** 2) / (np.sqrt(2.0 * np.pi) * sig_z)
    A = 1.0
    ht = np.where(tp >= 0.0, np.exp(-gam * tp) * np.cos(w0 * tp), 0.0)
    Ez = A * np.outer(ht, gz)

    E_grid = np.linspace(1.5, 2.5, 201)
    gamma, _ = eels_from_trajectory(t_nm, z_nm, Ez, v=0.4, t_center_nm=t_center,
                                    E_eV=E_grid, taper_frac=0.0)
    # Expected peak at E0: factor exp(-0.5 * (w0*sig_z/v)^2) from Gaussian width in z
    kz = w0 / 0.4
    z_factor = np.exp(-0.5 * (kz * sig_z) ** 2)
    # Re[INT_0^inf dt e^(-gam t) cos(w0 t) e^(i w0 t)] = 1/(2 gam) + gam/(2(gam^2 + 4 w0^2))
    t_peak = 0.5 / gam + 0.5 * gam / (gam ** 2 + 4.0 * w0 ** 2)
    expected = (ALPHA_FS / (np.pi * E0)) * A * z_factor * t_peak
    idx0 = int(np.argmin(np.abs(E_grid - E0)))
    np.testing.assert_allclose(gamma[idx0], expected, rtol=1e-2)
    assert gamma.min() >= -1e-4 * gamma.max()


def test_field_at_electron_tracks_trajectory():
    t_nm = np.linspace(0.0, 2000.0, 401)
    t_c = 1000.0
    z_nm = np.linspace(-300.0, 300.0, 121)
    v = 0.4
    # Put a known linear profile Ez(t, z) = z / 100
    Ez = np.broadcast_to((z_nm / 100.0)[None, :], (len(t_nm), len(z_nm)))
    t_fs, Ez_e, inside = field_at_electron(t_nm, z_nm, Ez, v, t_c)
    assert inside.any()
    expected = (v * (t_nm[inside] - t_c) / 100.0) * 1.439964547
    np.testing.assert_allclose(Ez_e[inside], expected, rtol=1e-6)


def test_standing_wave_and_spatial_dispersion_and_scan_pipeline(tmp_path):
    """End-to-end synthetic multi-x0 scan test producing Fig. 2h-i and Fig. 3g-k."""
    L_nm = 1200.0
    x0_half = np.linspace(0.0, 600.0, 7)
    t_nm = np.linspace(0.0, 6000.0, 300)
    t_c = 1000.0
    z_nm = np.linspace(-300.0, 300.0, 61)
    v = 0.4

    # Synthetic 2-mode Fabry-Perot + 1 azimuthal mode signal
    modes = [(1, 0.35, 0.5), (2, 0.72, 0.4), (3, 1.10, 0.3)]
    tp = t_nm - t_c
    gz = np.exp(-0.5 * (z_nm / 15.0) ** 2)

    for x0 in x0_half:
        sub = tmp_path / f"x0_{x0:06.1f}nm"
        sub.mkdir()
        sig_t = np.zeros_like(tp)
        for j, Ej, Aj in modes:
            kj = j * np.pi / L_nm
            w_j = Ej / HBAR_C_EV_NM
            amp = Aj * (np.cos(kj * (x0 + 0.5 * L_nm)) ** 2)
            sig_t += np.where(tp >= 0, amp * np.exp(-tp / 3000.0) * np.cos(w_j * tp), 0.0)
        Ez = np.outer(sig_t, gz).astype(np.float32)
        np.savez(sub / "eels_line.npz", t=t_nm, z=z_nm, Ez=Ez,
                 v=v, x0=x0, y0=20.0, t_center=t_c)
        np.savez(sub / "nearfield_probe.npz", t=t_nm, Ez=sig_t.astype(np.float32),
                 x0=x0, y0=20.0, zs=30.0, t_center=t_c)
        (sub / "run_info.json").write_text(json.dumps(dict(
            t_center_fs=t_c / C_NM_PER_FS, v=v, x0=x0, y0=20.0,
            R=15.0, L=L_nm, half_extent_nm=[1200.0, 600.0, 600.0], pml_nm=300.0,
        )))

    # Also test single-run postprocess.eels_spectrum on one directory
    eels_spectrum(str(tmp_path / "x0_0300.0nm"), emin=0.05, emax=3.0, ne=200)
    assert (tmp_path / "x0_0300.0nm" / "eels_spectrum.png").exists()
    assert (tmp_path / "x0_0300.0nm" / "eels_spacetime.png").exists()
    assert (tmp_path / "x0_0300.0nm" / "electron_field.png").exists()

    # Run full multi-trajectory scan analysis
    analyse_scan(str(tmp_path), emin=0.05, emax=3.0, ne=200, azimuthal_cut_eV=2.0)
    for fname in ("scan_summary.npz", "fig2h_electron_field.png",
                  "fig2i_nearfield.png", "fig3g_eels_map.png",
                  "fig3h_dispersion.png", "fig3ij_eta_time.png"):
        assert (tmp_path / fname).exists(), f"missing {fname}"

    # Verify standing_wave_model symmetry: antinodes at x = +-L/2 for odd & even j
    xs = np.array([-600.0, 0.0, 600.0])
    psi_j1 = standing_wave_model(xs, np.array([0.0]), L_nm, [0.35], [1.0], mode_orders=[1])
    np.testing.assert_allclose(np.abs(psi_j1[:, 0]), [1.0, 0.0, 1.0], atol=1e-12)
    psi_j2 = standing_wave_model(xs, np.array([0.0]), L_nm, [0.72], [1.0], mode_orders=[2])
    np.testing.assert_allclose(np.abs(psi_j2[:, 0]), [1.0, 1.0, 1.0], atol=1e-12)

    # Verify excitation_amplitude_time filtering returns finite arrays
    E_eV = np.linspace(0.05, 7.5, 300)
    G = np.exp(-((E_eV - 2.0) / 0.1) ** 2) + np.exp(-((E_eV - 6.0) / 0.1) ** 2)
    eta_lo = excitation_amplitude_time(E_eV, G, np.linspace(0, 10, 50), E_max=4.0)
    eta_hi = excitation_amplitude_time(E_eV, G, np.linspace(0, 10, 50))
    assert np.all(np.isfinite(eta_lo)) and not np.allclose(eta_lo, eta_hi)
    k_norm, disp = spatial_dispersion(x0_half, np.ones((len(x0_half), 10)))
    assert k_norm[0] == 0.0 and disp.shape[1] == 10

    # Verify spatial_dispersion maps |cos(k_j (x + L/2))|^2 -> physical k = k_j (not 2 k_j)
    x_fine = np.linspace(0.0, 600.0, 61)
    k_target = 6 * np.pi / L_nm
    G_sw = (np.cos(k_target * (x_fine + 0.5 * L_nm)) ** 2)[:, None]
    kn, sp = spatial_dispersion(x_fine, G_sw, wp_eV=WP_AG_EV)
    kp = WP_AG_EV / HBAR_C_EV_NM
    non_dc = kn > 0.1
    k_peak = kn[non_dc][int(np.argmax(sp[non_dc, 0]))]
    np.testing.assert_allclose(k_peak, k_target / kp, rtol=0.05)
