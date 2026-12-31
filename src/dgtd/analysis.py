"""
analysis.py — Physical EELS computation, analytical cylinder SPP dispersion,
time-domain excitation amplitude |eta_r~(x0, t)|, and Fig. 2 / Fig. 3
multi-trajectory analysis for Zhao et al., Phys. Rev. B 113, 085425 (2026).

CLI usage (after running a multi-x0 scan via scripts/run_scan.py):
    python -m dgtd.analysis scan_out/
"""
import argparse
import glob
import json
import os
import numpy as np
from scipy.optimize import brentq
from scipy.signal import find_peaks
from scipy.special import ive, kve

# Physical constants in solver units (length: nm, time: nm/c, energy: eV)
C_NM_PER_FS     = 299.792458
HBAR_EV_FS      = 0.6582119569
HBAR_C_EV_NM    = HBAR_EV_FS * C_NM_PER_FS      # 197.3269804 eV nm
ALPHA_FS        = 7.2973525693e-3               # e^2 / (4 pi eps0 hbar c)
E_UNIT_V_PER_NM = 1.439964547                   # e / (4 pi eps0 nm^2) in V/nm
WP_AG_EV        = 9.17                          # Drude plasma energy (eV)
GAMMA_AG_EV     = 0.021                         # Drude damping (eV)


def _trapz_weights(grid):
    """Composite trapezoidal quadrature weights for a 1D grid (uniform or not)."""
    grid = np.asarray(grid, dtype=float)
    n = len(grid)
    if n < 2:
        return np.zeros(n, dtype=float)
    w = np.empty(n, dtype=float)
    w[0] = 0.5 * (grid[1] - grid[0])
    w[-1] = 0.5 * (grid[-1] - grid[-2])
    if n > 2:
        w[1:-1] = 0.5 * (grid[2:] - grid[:-2])
    return w


def trim_recorded(t, *arrays):
    """Drop unfilled trailing zero rows from pre-allocated recorder arrays."""
    n = len(t)
    while n > 1 and t[n - 1] == 0:
        n -= 1
    return (t[:n],) + tuple(a[:n] for a in arrays)


def eels_from_trajectory(t_nm, z_nm, Ez, v, t_center_nm, E_eV,
                         taper_frac=0.12, z_max_nm=None):
    """
    Compute exact physical EELS loss probability Gamma_EELS(E) in eV^-1
    from recorded induced field Ez_ind(t, z) along the electron trajectory.

    Follows Paper Eqs. (3) and (5) and SI Sec. S7.B:
        E_z(z, w)     = INT dt E_z^ind(z, t) exp(+i w t)
        eta_code(w)   = INT dz E_z(z, w) exp(-i w z / v)
        Gamma_EELS(E) = (alpha_fs / (pi * E)) * Re[eta_code(E)]    [in eV^-1]

    where t is measured from closest approach (t = t_nm - t_center_nm) and
    Ez is in solver units e / (4 pi eps0 nm^2).

    Parameters
    ----------
    t_nm        : (nt,) simulation time in nm/c
    z_nm        : (nz,) z positions along trajectory in nm
    Ez          : (nt, nz) induced z-field in solver units
    v           : electron velocity in units of c
    t_center_nm : closest-approach simulation time in nm/c
    E_eV        : (ne,) energy-loss grid in eV (> 0)
    taper_frac  : one-sided raised-cosine taper on the final fraction of t
                  (0 disables)
    z_max_nm    : optional |z| <= z_max_nm restriction (e.g. physical domain)

    Returns
    -------
    gamma_per_eV : (ne,) physical loss probability Gamma_EELS(E) in eV^-1
    eta_code     : (ne,) complex integral INT dt dz Ez exp(i w (t - z/v))
    """
    t_nm = np.asarray(t_nm, dtype=float)
    z_nm = np.asarray(z_nm, dtype=float)
    Ez = np.asarray(Ez, dtype=float)
    E_eV = np.asarray(E_eV, dtype=float)

    if z_max_nm is not None:
        sel = np.abs(z_nm) <= float(z_max_nm) + 1e-9
        z_nm = z_nm[sel]
        Ez = Ez[:, sel]

    tp = t_nm - float(t_center_nm)
    wt = _trapz_weights(tp)
    wz = _trapz_weights(z_nm)

    if taper_frac > 0:
        k = int(taper_frac * len(tp))
        if k > 1:
            taper = np.ones(len(tp), dtype=float)
            taper[-k:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(k) / k))
            wt = wt * taper

    om = E_eV / HBAR_C_EV_NM                        # omega / c in nm^-1
    # Vectorised 2D Fourier transform: (ne, nt) @ (nt, nz) -> (ne, nz)
    Ezw = np.exp(1j * np.outer(om, tp)) @ (Ez * wt[:, None])
    phase_z = np.exp(-1j * np.outer(om, z_nm / float(v)))
    eta_code = np.sum(Ezw * phase_z * wz[None, :], axis=1)

    gamma_per_eV = (ALPHA_FS / (np.pi * np.maximum(E_eV, 1e-12))) * np.real(eta_code)
    return gamma_per_eV, eta_code


def field_at_electron(t_nm, z_nm, Ez, v, t_center_nm):
    """
    Evaluate Ez_ind(z_e(t), t) at the instantaneous electron position
    z_e(t) = v * (t - t_center), as in Paper Fig. 2(h) and SI Fig. S8(b)-(d).

    Returns (t_fs, Ez_e_V_per_nm, inside_mask) where t_fs is measured from
    closest approach and Ez_e_V_per_nm is in V/nm (0 outside z_nm range).
    """
    t_nm = np.asarray(t_nm, dtype=float)
    z_nm = np.asarray(z_nm, dtype=float)
    Ez = np.asarray(Ez, dtype=float)
    tp = t_nm - float(t_center_nm)
    z_e = float(v) * tp
    inside = (z_e >= z_nm[0]) & (z_e <= z_nm[-1])
    out = np.zeros(len(tp), dtype=float)
    for i in np.where(inside)[0]:
        out[i] = float(np.interp(z_e[i], z_nm, Ez[i]))
    return tp / C_NM_PER_FS, out * E_UNIT_V_PER_NM, inside


def round_trip_time(x0_nm, L_nm, vg):
    """
    SPP round-trip time t_1 + t_3 = 2 (L/2 - |x0|) / v_G in fs (Paper Sec. II.B).
    """
    dist_nm = np.maximum(0.0, 0.5 * L_nm - np.abs(np.asarray(x0_nm, dtype=float)))
    return 2.0 * dist_nm / (float(vg) * C_NM_PER_FS)


def return_time(x0_nm, L_nm, v, vg, delta_fs=0.0, theta_deg=0.0, cap="nearest"):
    """
    Generalized return time t_R = t_1 + t_2 (+ delta) for normal or oblique
    incidence at angle `theta_deg` in the xz-plane (generalizes Paper Eq. 8):

        (d_x - v sin(theta) T)^2 + (v cos(theta) T)^2 = (c t_2)^2,
        T = t_1 + t_2 + delta,   t_1 = |d_x| / v_G,   d_x = x_cap - x_0.

    Parameters
    ----------
    cap : "nearest" (default, Paper Eq. 8), "right" (+L/2), or "left" (-L/2).

    Returns (t_arrival_fs, t1_fs, t2_fs) with t_arrival_fs = t_1 + t_2 + delta.
    """
    x0 = np.asarray(x0_nm, dtype=float)
    if cap == "right":
        dx_nm = 0.5 * L_nm - x0
    elif cap == "left":
        dx_nm = -0.5 * L_nm - x0
    elif cap == "nearest":
        dx_nm = np.where(x0 >= 0.0, 0.5 * L_nm - x0, -0.5 * L_nm - x0)
    else:
        raise ValueError(f"unknown cap selector {cap!r}")

    dx_fs = dx_nm / C_NM_PER_FS                         # signed cap offset in light-fs
    t1 = np.abs(dx_fs) / float(vg)
    s = t1 + float(delta_fs)
    vv = float(v)
    v2 = vv * vv
    sin_th = float(np.sin(np.deg2rad(float(theta_deg))))

    # (1 - v^2) t2^2 - 2 v (v s - dx sin_th) t2 - (dx^2 - 2 dx v sin_th s + v^2 s^2) = 0
    b_half = vv * (vv * s - dx_fs * sin_th)
    c_term = dx_fs * dx_fs - 2.0 * dx_fs * vv * sin_th * s + v2 * s * s
    disc = b_half * b_half + (1.0 - v2) * c_term
    t2 = (b_half + np.sqrt(np.maximum(disc, 0.0))) / (1.0 - v2)
    return s + t2, t1, t2


def cylinder_dispersion(R_nm, k_norm, n=0, wp_eV=WP_AG_EV, eps_b=1.0,
                        eps_out=1.0):
    """
    Analytical SPP dispersion relation of an infinite lossless Drude cylinder
    of radius R_nm (Ashley & Emerson 1974; Paper SI Eq. S1).

    Parameters
    ----------
    R_nm    : cylinder radius in nm
    k_norm  : 1D array of dimensionless wavenumbers k / k_p (k_p = omega_p / c)
    n       : azimuthal mode order (0 = fundamental, 1, 2, ... = higher-order)
    wp_eV   : Drude bulk plasma energy in eV (9.17 eV for silver)
    eps_b   : background permittivity inside cylinder (1.0 in Paper DGTD)
    eps_out : permittivity of surrounding medium (1.0 for vacuum)

    Returns
    -------
    w_norm  : array of dimensionless frequencies omega / omega_p (NaN where
              no non-radiative bound SPP solution exists)
    """
    k_norm = np.atleast_1d(np.asarray(k_norm, dtype=float))
    kp = wp_eV / HBAR_C_EV_NM                       # nm^-1
    a = kp * float(R_nm)                            # dimensionless radius k_p R
    w_sp = 1.0 / np.sqrt(eps_b + eps_out)           # surface plasmon limit

    def residual(w, k):
        eps = eps_b - 1.0 / (w * w)
        nu = np.sqrt(k * k - eps * w * w)
        nup = np.sqrt(k * k - eps_out * w * w)
        za = nu * a
        zap = nup * a
        # Scaled Bessel ratios avoid overflow/underflow for large arguments:
        # I_n'(z)/I_n(z) = ive(n+1,z)/ive(n,z) + n/z
        # K_n'(z)/K_n(z) = -kve(n+1,z)/kve(n,z) + n/z
        alpha_n = ive(n + 1, za) / ive(n, za) + n / za
        beta_n = -kve(n + 1, zap) / kve(n, zap) + n / zap
        if n == 0:
            # For n = 0, TE and TM decouple; TM branch supports the SPP
            return nup * eps * alpha_n - nu * eps_out * beta_n
        term1 = (nu * nu) * (nup * nup) * (nup * eps * alpha_n - nu * eps_out * beta_n) * (nup * alpha_n - nu * beta_n)
        term2 = (n * n / (a * a)) * ((eps_out - eps) ** 2) * (k * k) * (w * w)
        return term1 - term2

    w_out = np.full_like(k_norm, np.nan, dtype=float)
    for i, k in enumerate(k_norm):
        if k <= 1e-6:
            continue
        w_hi = min(k / np.sqrt(eps_out), w_sp) * (1.0 - 1e-6)
        w_lo = 1e-4 * w_hi
        if w_hi <= w_lo:
            continue
        # Scan a fine grid for sign changes to handle n >= 1 cutoffs robustly
        grid = np.linspace(w_lo, w_hi, 200)
        vals = np.array([residual(w, k) for w in grid])
        sign_changes = np.where(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]
        if sign_changes.size:
            # Highest bound root below w_sp corresponds to the SPP branch
            idx = int(sign_changes[-1])
            w_out[i] = brentq(residual, grid[idx], grid[idx + 1], args=(k,),
                              xtol=1e-12, rtol=1e-12)
    return w_out


def excitation_amplitude_time(E_eV, Gamma, t_fs, E_min=None, E_max=None):
    """
    Time-domain excitation amplitude eta_r~(t) from Gamma_EELS(E) via Paper
    Eqs. (5)-(6) and SI Sec. S1:

        eta_r~(t) = -(1 / (2 pi)) INT_{E_min}^{E_max} dE Gamma_EELS(E) sin(E t / hbar)

    Supports 1D Gamma (nE,) or 2D map Gamma (nx, nE). Optional E_min / E_max
    implements the frequency filtering of Paper Fig. 3(i)-(j) and Fig. S1
    to isolate fundamental (n = 0) vs. higher-order azimuthal modes.
    """
    E_eV = np.asarray(E_eV, dtype=float)
    Gamma = np.asarray(Gamma, dtype=float)
    t_fs = np.asarray(t_fs, dtype=float)

    mask = np.ones(len(E_eV), dtype=bool)
    if E_min is not None:
        mask &= (E_eV >= float(E_min))
    if E_max is not None:
        mask &= (E_eV <= float(E_max))
    E_sel = E_eV[mask]
    wE = _trapz_weights(E_sel)
    sin_mat = np.sin(np.outer(E_sel / HBAR_EV_FS, t_fs))        # (nE_sel, nt)

    if Gamma.ndim == 1:
        G_sel = Gamma[mask]
        return -(1.0 / (2.0 * np.pi)) * ((G_sel * wE) @ sin_mat)
    G_sel = Gamma[:, mask]                                      # (nx, nE_sel)
    return -(1.0 / (2.0 * np.pi)) * ((G_sel * wE[None, :]) @ sin_mat)


def unfold_symmetric_scan(x0_nm, arr, axis=0):
    """
    Mirror-unfold a half-wire scan x0 in [0, L/2] to [-L/2, L/2] (Paper Sec. III.C).
    If negative x0 values are already present, returns sorted inputs unchanged.
    """
    x0_nm = np.asarray(x0_nm, dtype=float)
    arr = np.asarray(arr)
    order = np.argsort(x0_nm)
    x0_nm = x0_nm[order]
    arr = np.take(arr, order, axis=axis)
    if x0_nm[0] < -1e-6:
        return x0_nm, arr
    pos = x0_nm > 1e-6
    x_neg = -x0_nm[pos][::-1]
    arr_neg = np.flip(np.compress(pos, arr, axis=axis), axis=axis)
    return np.concatenate([x_neg, x0_nm]), np.concatenate([arr_neg, arr], axis=axis)


def spatial_dispersion(x0_nm, Gamma_map, wp_eV=WP_AG_EV, pad_factor=8):
    """
    Compute spatial Fourier transform |Gamma_EELS(k, w)| along the wire axis
    (Paper Fig. 3(h)). Automatically unfolds half-wire scans [0, L/2].

    Because EELS intensity maps the standing-wave intensity
    |cos(k_j x0)|^2 = (1 + cos(2 k_j x0)) / 2, its spatial FT peaks at
    q = 2 k_j. We therefore report the physical SPP wavevector k = q / 2 so
    the discrete Fabry-Perot modes align 1:1 with the analytical cylinder
    dispersion omega(k).

    Returns (k_norm, disp_map) where k_norm = k / k_p >= 0 and disp_map has
    shape (nk, nE).
    """
    x_full, G_full = unfold_symmetric_scan(x0_nm, Gamma_map, axis=0)
    dx = float(np.median(np.diff(x_full)))
    nx = len(x_full)
    nfft = max(nx * pad_factor, 512)
    spec_k = np.abs(np.fft.rfft(G_full, n=nfft, axis=0)) * dx
    k_nm = np.pi * np.fft.rfftfreq(nfft, d=dx)          # k = q / 2 = (2*pi*f) / 2
    kp = wp_eV / HBAR_C_EV_NM
    return k_nm / kp, spec_k


def standing_wave_model(x_nm, t_fs, L_nm, E_modes_eV, amplitudes,
                        mode_orders=None):
    """
    Fabry-Perot standing-wave / LDOS toy model (Paper Fig. 3(k) & SI Eq. S5):

        psi_standing(x, t) = SUM_j A_j cos^2(k_j (x + L/2)) exp(-i w_j t)

    with k_j = j pi / L (antinodes at the wire caps x = +-L/2, matching
    Fig. S3(b) for both odd and even j). Returns complex array (nx, nt).
    """
    x_nm = np.asarray(x_nm, dtype=float)
    t_fs = np.asarray(t_fs, dtype=float)
    E_modes_eV = np.asarray(E_modes_eV, dtype=float)
    amplitudes = np.asarray(amplitudes, dtype=float)
    if mode_orders is None:
        mode_orders = np.arange(1, len(E_modes_eV) + 1, dtype=float)
    else:
        mode_orders = np.asarray(mode_orders, dtype=float)

    psi = np.zeros((len(x_nm), len(t_fs)), dtype=np.complex128)
    inside = np.abs(x_nm) <= 0.5 * L_nm
    for j, Ej, Aj in zip(mode_orders, E_modes_eV, amplitudes):
        kj = j * np.pi / float(L_nm)
        spatial = np.where(inside, np.cos(kj * (x_nm + 0.5 * L_nm)) ** 2, 0.0)
        temporal = np.exp(-1j * (Ej / HBAR_EV_FS) * t_fs)
        psi += Aj * np.outer(spatial, temporal)
    return psi


def analyse_scan(scan_dir, emin=0.05, emax=7.5, ne=800, taper_frac=0.12,
                 azimuthal_cut_eV=5.0, vg=0.5, delta_fs=1.0, tmax_fs=25.0):
    """
    Assemble and plot Paper Fig. 2(h)-(i) and Fig. 3(g)-(k) from a directory
    of single-trajectory runs produced by scripts/run_scan.py.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dirs = sorted(d for d in glob.glob(os.path.join(scan_dir, "x0_*"))
                      if os.path.isdir(d) and os.path.exists(os.path.join(d, "eels_line.npz")))
    summary_path = os.path.join(scan_dir, "scan_summary.npz")

    nf_list = []
    t_nf_ref = None
    if run_dirs:
        E_eV = np.linspace(emin, emax, ne)
        x0_list = []
        gamma_list = []
        e_at_e_list = []
        t_e_ref = None
        meta = {}

        for rd in run_dirs:
            info_p = os.path.join(rd, "run_info.json")
            if os.path.exists(info_p):
                with open(info_p) as fh:
                    meta = json.load(fh)
            d = np.load(os.path.join(rd, "eels_line.npz"))
            t, Ez = trim_recorded(d['t'], d['Ez'])
            z = d['z']
            v = float(d['v'])
            x0 = float(d['x0'])
            t_c = float(d['t_center']) if 't_center' in d.files else 0.0

            # Restrict z integral to physical domain if known
            ext = meta.get("half_extent_nm")
            pml = meta.get("pml_nm", 300.0)
            z_phys = (ext[2] - pml) if ext else None

            gamma, _ = eels_from_trajectory(t, z, Ez, v, t_c, E_eV,
                                            taper_frac=taper_frac, z_max_nm=z_phys)
            t_fs, Ez_e, _ = field_at_electron(t, z, Ez, v, t_c)

            x0_list.append(x0)
            gamma_list.append(gamma)
            if t_e_ref is None:
                t_e_ref = t_fs
            e_at_e_list.append(np.interp(t_e_ref, t_fs, Ez_e))

            nf_path = os.path.join(rd, "nearfield_probe.npz")
            if os.path.exists(nf_path):
                nd = np.load(nf_path)
                tn, En = trim_recorded(nd['t'], nd['Ez'])
                tn_fs = (tn - float(nd['t_center'])) / C_NM_PER_FS
                if t_nf_ref is None:
                    t_nf_ref = tn_fs
                nf_list.append(np.interp(t_nf_ref, tn_fs, np.abs(En) * E_UNIT_V_PER_NM))

        x0_arr = np.array(x0_list)
        order = np.argsort(x0_arr)
        x0_arr = x0_arr[order]
        G_half = np.array(gamma_list)[order]                # (nx_half, ne)
        Ee_half = np.array(e_at_e_list)[order]              # (nx_half, nt)

        L_nm = float(meta.get("L", 1200.0))
        R_nm = float(meta.get("R", 15.0))
        v_el = float(meta.get("v", 0.4))

        x_full, G_full = unfold_symmetric_scan(x0_arr, G_half, axis=0)
        w_norm = E_eV / WP_AG_EV

        # ---- Save consolidated scan data
        np.savez_compressed(
            summary_path,
            x0_half_nm=x0_arr, x0_full_nm=x_full, E_eV=E_eV, w_norm=w_norm,
            Gamma_full=G_full, t_e_fs=t_e_ref, Ez_at_e_V_per_nm=Ee_half,
            L_nm=L_nm, R_nm=R_nm, v=v_el,
        )
        n_traj = len(run_dirs)
    elif os.path.exists(summary_path):
        sd = np.load(summary_path)
        x0_arr = sd['x0_half_nm']
        x_full = sd['x0_full_nm']
        E_eV = sd['E_eV']
        w_norm = sd['w_norm']
        G_full = sd['Gamma_full']
        t_e_ref = sd['t_e_fs']
        Ee_half = sd['Ez_at_e_V_per_nm']
        L_nm = float(sd['L_nm'])
        R_nm = float(sd['R_nm'])
        v_el = float(sd['v'])
        # Recover non-negative half-scan slice for spatial_dispersion
        pos_half = x_full >= -1e-6
        G_half = G_full[pos_half]
        n_traj = len(x0_arr)
    else:
        raise FileNotFoundError(
            f"no x0_* trajectory directories with eels_line.npz or scan_summary.npz in {scan_dir}"
        )

    # ---- Fig. 2(h): Ez at moving electron + return time t_1 + t_2
    sel_t = (t_e_ref >= 0.0) & (t_e_ref <= 5.0)
    if sel_t.any():
        fig, ax = plt.subplots(figsize=(6, 5))
        M = Ee_half[:, sel_t].T * 1e6                   # V/nm -> kV/m
        t_sel = t_e_ref[sel_t]
        # Scale colorbar to the post-prompt returning-wave window (t >= 1.5 fs)
        # so the faint returning SPP ridge along t_1 + t_2 is clearly visible
        # instead of being washed out by the ~4000 kV/m direct passage peak.
        late = t_sel >= 1.5
        lim = (np.nanpercentile(np.abs(M[late]), 95) if late.any() else 0.0) or (
            np.nanpercentile(np.abs(M), 98) or 1.0
        )
        ex = [x0_arr[0] / 1000.0, x0_arr[-1] / 1000.0, t_sel[0], t_sel[-1]]
        im = ax.imshow(M, origin='lower', aspect='auto', extent=ex,
                       cmap='RdBu_r', vmin=-lim, vmax=lim)
        xf = np.linspace(x0_arr[0], x0_arr[-1], 200)
        t_ret, _, _ = return_time(xf, L_nm, v_el, vg, delta_fs=delta_fs)
        ax.plot(xf / 1000.0, t_ret, color='magenta', lw=1.8, label=r'$t_1 + t_2$')
        ax.set_ylim(0, 5.0)
        ax.set_xlabel(r'$x_0$ ($\mu$m)'); ax.set_ylabel('t (fs)')
        ax.set_title(r'Fig. 2(h): $E_z^{\rm ind}(z_e(t), t)$ at electron position')
        ax.legend(loc='upper right')
        fig.colorbar(im, ax=ax, extend='both', label=r'$E_z^{\rm ind}$ (kV m$^{-1}$)')
        fig.savefig(os.path.join(scan_dir, "fig2h_electron_field.png"),
                    dpi=200, bbox_inches='tight')
        plt.close(fig)

    # ---- Fig. 2(i): Near-field |Ez(r_s, t)| + round-trip time t_1 + t_3
    if nf_list:
        nf_half = np.array(nf_list)[order]
        sel_nf = (t_nf_ref >= 0.0) & (t_nf_ref <= 20.0)
        if sel_nf.any():
            fig, ax = plt.subplots(figsize=(6, 5))
            M = nf_half[:, sel_nf].T * 1e3              # V/nm -> V/um
            ex = [x0_arr[0] / 1000.0, x0_arr[-1] / 1000.0,
                  t_nf_ref[sel_nf][0], t_nf_ref[sel_nf][-1]]
            im = ax.imshow(M, origin='lower', aspect='auto', extent=ex,
                           cmap='viridis', vmin=0,
                           vmax=np.nanpercentile(M, 99) or 1.0)
            xf = np.linspace(x0_arr[0], x0_arr[-1], 200)
            ax.plot(xf / 1000.0, round_trip_time(xf, L_nm, vg),
                    'w--', lw=1.5, label=r'$t_1 + t_3$')
            ax.set_ylim(0, 20.0)
            ax.set_xlabel(r'$x_0$ ($\mu$m)'); ax.set_ylabel('t (fs)')
            ax.set_title(r'Fig. 2(i): $|E_z^{\rm ind}(\mathbf{r}_s, t)|$ near wire surface')
            ax.legend(loc='upper right')
            fig.colorbar(im, ax=ax, label=r'$|E_z^{\rm ind}|$ (V $\mu$m$^{-1}$)')
            fig.savefig(os.path.join(scan_dir, "fig2i_nearfield.png"),
                        dpi=200, bbox_inches='tight')
            plt.close(fig)

    # ---- Fig. 3(g): Spatially resolved EELS map Gamma_EELS(x0, w/wp)
    fig, ax = plt.subplots(figsize=(7, 5))
    ex = [x_full[0] / 1000.0, x_full[-1] / 1000.0, w_norm[0], w_norm[-1]]
    im = ax.imshow(np.maximum(G_full, 0.0).T, origin='lower', aspect='auto',
                   extent=ex, cmap='viridis',
                   vmax=np.nanpercentile(np.maximum(G_full, 0.0), 99.5) or 1.0)
    ax.axhline(1.0 / np.sqrt(2.0), color='orange', lw=1.2,
               label=r'$\omega/\omega_p = 1/\sqrt{2}$')
    ax.set_xlabel(r'$x_0$ ($\mu$m)')
    ax.set_ylabel(r'$\omega / \omega_p$')
    ax.set_title(r'Fig. 3(g): $\Gamma_{\rm EELS}(x_0, \omega)$')
    ax.legend(loc='upper right')
    fig.colorbar(im, ax=ax, label=r'$\Gamma_{\rm EELS}$ (eV$^{-1}$)')
    fig.savefig(os.path.join(scan_dir, "fig3g_eels_map.png"),
                dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---- Fig. 3(h): Dispersion relation |Gamma_EELS(k, w)| + analytical cylinder
    k_norm, disp = spatial_dispersion(x0_arr, G_half, wp_eV=WP_AG_EV)
    k_max = min(2.0, float(k_norm[-1]))
    sel_k = k_norm <= k_max
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ex = [k_norm[sel_k][0], k_norm[sel_k][-1], w_norm[0], w_norm[-1]]
    ax.imshow(disp[sel_k].T, origin='lower', aspect='auto', extent=ex,
              cmap='viridis', vmax=np.nanpercentile(disp[sel_k], 99.5) or 1.0)
    kk = np.linspace(0.02, k_max, 200)
    for n_ord, ls, lbl in [(0, '-', 'inf. cylinder n=0'),
                           (1, '--', 'inf. cylinder n=1')]:
        wn = cylinder_dispersion(R_nm, kk, n=n_ord, wp_eV=WP_AG_EV)
        ax.plot(kk, wn, color='hotpink', ls=ls, lw=1.6, label=lbl)
    ax.plot(kk, kk, 'w-', lw=1.2, label='light line')
    ax.plot(kk, v_el * kk, 'r-', lw=1.2, label=f'v={v_el}c')
    ax.set_xlim(0, k_max); ax.set_ylim(0, min(0.8, w_norm[-1]))
    ax.set_xlabel(r'$k / k_p$'); ax.set_ylabel(r'$\omega / \omega_p$')
    ax.set_title(r'Fig. 3(h): $|\Gamma_{\rm EELS}(k, \omega)|$')
    ax.legend(loc='lower right', fontsize=8)
    fig.savefig(os.path.join(scan_dir, "fig3h_dispersion.png"),
                dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---- Fig. 3(i)-(j): |eta_r~(x0, t)| without and with azimuthal modes
    t_grid = np.linspace(0.0, tmax_fs, 400)
    eta_no_az = np.abs(excitation_amplitude_time(
        E_eV, G_full, t_grid, E_min=emin, E_max=azimuthal_cut_eV))
    eta_full = np.abs(excitation_amplitude_time(
        E_eV, G_full, t_grid, E_min=emin, E_max=emax))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, data, title in [
        (axes[0], eta_no_az, f'Fig. 3(i): No Azimuth. Modes (E <= {azimuthal_cut_eV} eV)'),
        (axes[1], eta_full,  'Fig. 3(j): With Azimuth. Modes'),
    ]:
        ex = [x_full[0] / 1000.0, x_full[-1] / 1000.0, t_grid[0], t_grid[-1]]
        ax.imshow(data.T, origin='lower', aspect='auto', extent=ex,
                  cmap='viridis', vmax=np.nanpercentile(data, 99.5) or 1.0)
        xf = np.linspace(x_full[0], x_full[-1], 200)
        ax.plot(xf / 1000.0, round_trip_time(xf, L_nm, vg), 'k--', lw=1.2,
                label=r'$t_1 + t_3$')
        ax.set_xlabel(r'$x_0$ ($\mu$m)'); ax.set_title(title)
        ax.legend(loc='upper right')
    axes[0].set_ylabel('t (fs)')
    fig.savefig(os.path.join(scan_dir, "fig3ij_eta_time.png"),
                dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---- Fig. 3(k): Fabry-Perot standing-wave model from extracted n=0 peaks
    sel_n0 = E_eV <= azimuthal_cut_eV
    G_max_x = np.max(np.maximum(G_full[:, sel_n0], 0.0), axis=0)
    pks, _ = find_peaks(G_max_x, prominence=0.03 * (G_max_x.max() or 1.0))
    if pks.size >= 2:
        E_modes = E_eV[sel_n0][pks]
        A_modes = G_max_x[pks]
        psi = standing_wave_model(x_full, t_grid, L_nm, E_modes, A_modes)
        fig, ax = plt.subplots(figsize=(6, 4.8))
        ex = [x_full[0] / 1000.0, x_full[-1] / 1000.0, t_grid[0], t_grid[-1]]
        M = np.abs(np.imag(psi)).T
        ax.imshow(M, origin='lower', aspect='auto', extent=ex, cmap='viridis',
                  vmax=np.nanpercentile(M, 99.5) or 1.0)
        xf = np.linspace(x_full[0], x_full[-1], 200)
        ax.plot(xf / 1000.0, round_trip_time(xf, L_nm, vg), 'w--', lw=1.3,
                label=r'$t_1 + t_3$')
        ax.set_xlabel(r'$x_0$ ($\mu$m)'); ax.set_ylabel('t (fs)')
        ax.set_title(r'Fig. 3(k): $|\mathrm{Im}[\psi_{\rm standing}(x_0, t)]|$')
        ax.legend(loc='upper right')
        fig.savefig(os.path.join(scan_dir, "fig3k_standing_model.png"),
                    dpi=200, bbox_inches='tight')
        plt.close(fig)

    print(f"Scan analysis complete ({n_traj} trajectories) -> {scan_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scan_dir", help="directory containing x0_* run folders")
    ap.add_argument("--emin", type=float, default=0.05)
    ap.add_argument("--emax", type=float, default=7.5)
    ap.add_argument("--ne", type=int, default=800)
    ap.add_argument("--taper", type=float, default=0.12)
    ap.add_argument("--az-cut", type=float, default=5.0,
                    help="energy cutoff (eV) separating fundamental n=0 from azimuthal modes")
    ap.add_argument("--vg", type=float, default=0.5,
                    help="reference SPP group velocity in units of c")
    ap.add_argument("--delta-fs", type=float, default=1.0,
                    help="formation delay Delta (fs) in Paper Eq. (8)")
    ap.add_argument("--tmax", type=float, default=25.0)
    a = ap.parse_args()
    analyse_scan(a.scan_dir, emin=a.emin, emax=a.emax, ne=a.ne,
                 taper_frac=a.taper, azimuthal_cut_eV=a.az_cut,
                 vg=a.vg, delta_fs=a.delta_fs, tmax_fs=a.tmax)
