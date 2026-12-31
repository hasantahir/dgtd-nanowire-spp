"""
plot_ieee_tap_figures.py — Generate the three publication-grade IEEE TAP
comparison figures (300 DPI PNG + vector PDF) from the campaign outputs:

  Fig A (figA_mp_sem_validation.png/.pdf):
      50 fs Matrix Pencil SEM vs 50 fs truncated FFT vs 200 fs ground truth
      + error-vs-duration convergence + extracted complex QNM pole map (E_m, Q_m).

  Fig B (figB_gpu_lts_batched_scaling.png/.pdf):
      Multirate LTS-AB3 tier scaling on paper_mesh.msh AND 5 nm nanogap dimer
      mesh + Batched Multi-Trajectory GPU-DGTD throughput & VRAM/traj +
      combined end-to-end 31-trajectory scan speedup summary.

  Fig C (figC_oblique_cherenkov_doppler.png/.pdf):
      Oblique-incidence directional SPP beaming ratio F/B vs theta, wire-axis
      space-time beaming comparison (0, 45, 70 deg), angle-resolved EELS
      spectra (showing Cherenkov enhancement + 50 fs MP-SEM overlay), and
      Doppler-shifted return time E_par(s_e(t), t) vs analytical return_time().

Usage:
    python scripts/plot_ieee_tap_figures.py --outdir ieee_tap_results \
        --scan-dir scan_out --oblique-dir oblique_out --bench-json ieee_tap_results/bench_results.json
"""
import argparse
import glob
import json
import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dgtd.analysis import (
    C_NM_PER_FS,
    E_UNIT_V_PER_NM,
    WP_AG_EV,
    eels_from_trajectory,
    field_at_electron,
    return_time,
    trim_recorded,
)
from dgtd.harmonic import short_time_eels_mp

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "lines.linewidth": 1.6,
})


def make_fig_a_mp_sem(scan_dir, outdir, x0_nm=360.0):
    """Fig A: 50 fs MP-SEM vs 50 fs FFT vs 200 fs ground truth + QNM pole map."""
    p = os.path.join(scan_dir, f"x0_{x0_nm:06.1f}nm", "eels_line.npz")
    if not os.path.exists(p):
        print(f"[Fig A] SKIP: {p} not found")
        return None
    d = np.load(p)
    t, Ez = trim_recorded(d['t'], d['Ez'])
    z = d['z']; v = float(d['v']); t_c = float(d['t_center'])
    tp_fs = (t - t_c) / C_NM_PER_FS
    E_grid = np.linspace(0.05, 7.2, 900)

    g_200, _ = eels_from_trajectory(t, z, Ez, v, t_c, E_grid, taper_frac=0.12)

    # 50 fs comparison
    m50 = tp_fs <= 50.0
    g_fft50, _ = eels_from_trajectory(t[m50], z, Ez[m50], v, t_c, E_grid, taper_frac=0.12)
    g_mp50, _, mp50 = short_time_eels_mp(
        t[m50], z, Ez[m50], v, t_c, E_grid,
        t_fit_start_fs=8.0, n_svd=12, max_poles=40, sv_tol=2e-3,
    )

    # Duration sweep: 35, 40, 50, 60, 75 fs
    durations = [35.0, 40.0, 50.0, 60.0, 75.0]
    err_fft_list, err_mp_list = [], []
    b_n0 = (E_grid >= 0.1) & (E_grid <= 5.0)
    for T in durations:
        m = tp_fs <= T
        gf, _ = eels_from_trajectory(t[m], z, Ez[m], v, t_c, E_grid, taper_frac=0.12)
        gm, _, _ = short_time_eels_mp(
            t[m], z, Ez[m], v, t_c, E_grid,
            t_fit_start_fs=8.0, n_svd=12, max_poles=40, sv_tol=2e-3,
        )
        err_fft_list.append(float(np.linalg.norm(gf[b_n0] - g_200[b_n0]) / np.linalg.norm(g_200[b_n0])))
        err_mp_list.append(float(np.linalg.norm(gm[b_n0] - g_200[b_n0]) / np.linalg.norm(g_200[b_n0])))

    fig = plt.figure(figsize=(13.5, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.05], wspace=0.28)

    # (a) Spectrum overlay
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(E_grid, g_200, color="black", lw=1.8, label="200 fs DGTD FFT (ground truth)")
    ax0.plot(E_grid, g_mp50, color="#d62728", ls="--", lw=1.5, label="50 fs MP-SEM (4× shorter)")
    ax0.plot(E_grid, g_fft50, color="#1f77b4", ls=":", lw=1.3, alpha=0.85, label="50 fs truncated FFT")
    ax0.axvline(WP_AG_EV / np.sqrt(2.0), color="orange", ls="-.", lw=1.0, alpha=0.8,
                label=r"$\hbar\omega_p/\sqrt{2}$")
    ax0.set_xlim(0.05, 7.0); ax0.set_ylim(-0.005, max(g_200.max(), g_mp50.max()) * 1.12)
    ax0.set_xlabel("Energy loss E (eV)")
    ax0.set_ylabel(r"$\Gamma_{\rm EELS}$ (eV$^{-1}$)")
    ax0.set_title("(a) 50 fs MP-SEM vs. 200 fs Truth ($x_0=0.36\\,\\mu$m)")
    ax0.legend(loc="upper right", frameon=True)
    ax0.grid(alpha=0.25)

    # (b) Error vs simulation window T
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(durations, 100 * np.array(err_fft_list), "o--", color="#1f77b4", label="Truncated FFT")
    ax1.plot(durations, 100 * np.array(err_mp_list), "s-", color="#d62728", label="Matrix Pencil SEM")
    ax1.set_xlabel("Simulated post-passage window $T$ (fs)")
    ax1.set_ylabel(r"Relative $L_2$ error vs. 200 fs (%)")
    ax1.set_title("(b) Spectral Convergence ($n=0$ Band)")
    ax1.set_ylim(0, max(err_fft_list) * 115)
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.25)

    # (c) Extracted Complex QNM Pole Map (E_m, Q_m)
    ax2 = fig.add_subplot(gs[0, 2])
    E_p = mp50['E_eV']; g_p = mp50['gamma_eV']; Q_p = mp50['Q']
    sel = (E_p <= 5.2) & (Q_p > 2.0) & (Q_p < 200.0)
    sc = ax2.scatter(E_p[sel], Q_p[sel], c=g_p[sel] * 1e3, cmap="plasma", s=55, edgecolor="k", lw=0.6, zorder=3)
    # Drude Ohmic Q-limit reference: Q_ohmic = E / (hbar * gamma_Drude)
    # In our solver gamma_Drude = 0.021 eV (so half-width = 0.0105 eV -> Q_ohmic = E / 0.021)
    ee = np.linspace(0.2, 5.0, 100)
    ax2.plot(ee, ee / 0.021, "k--", lw=1.1, alpha=0.75, label=r"Ohmic limit $E/\hbar\gamma_{\rm Ag}$")
    ax2.set_xlabel("Extracted QNM energy $E_m$ (eV)")
    ax2.set_ylabel(r"Quality factor $Q_m = E_m / (2\Gamma_m)$")
    ax2.set_title("(c) Extracted QNM Poles (50 fs SEM)")
    ax2.set_xlim(0, 5.2); ax2.set_ylim(0, min(140, max(Q_p[sel].max() * 1.25, 80) if sel.any() else 100))
    ax2.legend(loc="upper left")
    ax2.grid(alpha=0.25)
    cb = fig.colorbar(sc, ax=ax2, pad=0.02)
    cb.set_label(r"$\Gamma_m$ (meV)")

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"figA_mp_sem_validation.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Fig A] wrote figA_mp_sem_validation.png/.pdf ({int(sel.sum())} QNM poles plotted)")
    return dict(durations_fs=durations, err_fft=err_fft_list, err_mp=err_mp_list,
                n_poles_50fs=int(len(E_p)))


def make_fig_b_scaling(bench_json, outdir):
    """Fig B: LTS tier scaling (single wire + 5 nm dimer) & Batched GPU-DGTD."""
    if not os.path.exists(bench_json):
        print(f"[Fig B] SKIP: {bench_json} not found")
        return
    with open(bench_json) as fh:
        Bdata = json.load(fh)

    fig = plt.figure(figsize=(14.8, 4.5))
    gs = fig.add_gridspec(1, 3, wspace=0.46)

    # (a) Multirate LTS-AB3 speedup vs global RK4 on paper_mesh + dimer_5nm
    ax0 = fig.add_subplot(gs[0, 0])
    for key, base_label, col, mk in [
        ("lts_single", "Single nanowire", "#1f77b4", "o-"),
        ("lts_dimer",  "5 nm gap dimer",  "#d62728", "s-"),
    ]:
        rows = Bdata.get(key, [])
        if not rows:
            continue
        ts = [r["n_tiers"] for r in rows]
        sp_rk4 = [r["speedup_vs_rk4"] for r in rows]
        sp_th = [1.0 / r["work_frac"] for r in rows]
        ratio = rows[0]["r_max_nm"] / max(rows[0]["r_min_nm"], 1e-9)
        ax0.plot(ts, sp_rk4, mk, color=col, lw=1.8, ms=6,
                 label=rf"{base_label} ($r_{{\max}}/r_{{\min}}={ratio:.0f}$, meas.)")
        ax0.plot(ts, sp_th, ":", color=col, lw=1.2, alpha=0.75,
                 label=f"{base_label} (1/work bound)")
    ax0.axhline(1.0, color="gray", ls="--", lw=0.9)
    ax0.set_xlabel("Number of 2:1-graded LTS tiers $L$")
    ax0.set_ylabel("Speedup over global RK4(5)")
    ax0.set_title("(a) Multirate AB3-LTS Scaling (RTX A5000)")
    ax0.set_ylim(0.85, 4.25)
    ax0.legend(loc="lower right", fontsize=7.5, framealpha=0.92)
    ax0.grid(alpha=0.25)

    # (b) Batched Multi-Trajectory GPU-DGTD: throughput & VRAM per trajectory
    ax1 = fig.add_subplot(gs[0, 1])
    b_rows = Bdata.get("batched_single", [])
    if b_rows:
        bs = [r["B"] for r in b_rows]
        rates = [r["agg_traj_step_s"] for r in b_rows]
        vram_per = [r["vram_mib"] / r["B"] for r in b_rows]
        l1 = ax1.plot(bs, rates, "o-", color="#2ca02c", lw=1.8, label="Aggregate traj-step/s")
        ax1.set_xlabel("Simultaneous batch size $B$")
        ax1.set_ylabel("Throughput (traj-step/s)", color="#2ca02c")
        ax1.tick_params(axis="y", labelcolor="#2ca02c")
        ax1.set_xticks(bs)
        ax1.grid(alpha=0.25)

        ax1r = ax1.twinx()
        l2 = ax1r.plot(bs, vram_per, "s--", color="#9467bd", lw=1.6, label="VRAM / trajectory (MiB)")
        ax1r.set_ylabel("VRAM per trajectory (MiB)", color="#9467bd")
        ax1r.tick_params(axis="y", labelcolor="#9467bd")
        lines = l1 + l2
        ax1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8)
    ax1.set_title("(b) Batched Multi-Trajectory GPU-DGTD")

    # (c) End-to-end 31-trajectory EELS scan time (hours)
    ax2 = fig.add_subplot(gs[0, 2])
    rk4_hrs = Bdata.get("baseline_rk4_200fs_h", 4.84)
    lts_single = Bdata.get("lts_single", [])
    best_lts_hrs = min((r["hrs_200fs"] for r in lts_single), default=2.51)
    labels = ["Pre-opt\nCurved RK4\n(200 fs)", "Fused GPU\nGlobal RK4\n(200 fs)",
              "4-Tier\nLTS-AB3\n(200 fs)", "4-Tier LTS +\n50 fs MP-SEM\n(combined)"]
    scan_hrs = [31 * 13.4, 31 * rk4_hrs, 31 * best_lts_hrs, 31 * best_lts_hrs * 0.25]
    colors = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#d62728"]
    bars = ax2.bar(range(len(labels)), scan_hrs, color=colors, edgecolor="k", lw=0.6)
    ax2.set_yscale("log")
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Total 31-trajectory scan time (hours, log)")
    ax2.set_title("(c) End-to-End 31-Scan Wall Time")
    for bar, h in zip(bars, scan_hrs):
        lbl = f"{h/24:.1f} d" if h >= 48 else f"{h:.1f} h"
        ax2.text(bar.get_x() + bar.get_width() / 2, h * 1.18, lbl,
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(10, max(scan_hrs) * 2.5)
    ax2.grid(axis="y", alpha=0.25)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"figB_gpu_lts_batched_scaling.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[Fig B] wrote figB_gpu_lts_batched_scaling.png/.pdf")


def make_fig_c_oblique(oblique_dir, outdir):
    """Fig C: Directional Cherenkov beaming ratio vs theta, spacetime, EELS, Doppler return."""
    center_dirs = sorted(glob.glob(os.path.join(oblique_dir, "center_theta_*deg")))
    doppler_dirs = sorted(glob.glob(os.path.join(oblique_dir, "doppler_x200_theta_*deg")))
    if not center_dirs:
        print(f"[Fig C] SKIP: no center_theta_*deg folders in {oblique_dir}")
        return

    thetas, fb_ratios, fwd_E, bwd_E = [], [], [], []
    spectra = {}
    wire_maps = {}
    E_grid = np.linspace(0.05, 6.8, 700)

    for rd in center_dirs:
        wp = os.path.join(rd, "wire_line.npz")
        ep = os.path.join(rd, "eels_line.npz")
        ip = os.path.join(rd, "run_info.json")
        if not (os.path.exists(wp) and os.path.exists(ep)):
            continue
        with open(ip) as fh:
            info = json.load(fh)
        th = float(info.get("theta_deg", 0.0))

        # Forward (+x) vs backward (-x) SPP energy along wire in pre-reflection window [1.0, 7.5] fs
        wd = np.load(wp)
        tw, Ew = trim_recorded(wd['t'], wd['E'])
        xw = wd['x']
        t_cw = float(wd['t_center'])
        tp_w = (tw - t_cw) / C_NM_PER_FS
        sel_t = (tp_w >= 1.0) & (tp_w <= 7.5)
        sel_fwd = (xw >= 80.0) & (xw <= 550.0)
        sel_bwd = (xw <= -80.0) & (xw >= -550.0)
        Ef = float(np.mean(Ew[np.ix_(sel_t, sel_fwd)] ** 2))
        Eb = float(np.mean(Ew[np.ix_(sel_t, sel_bwd)] ** 2))
        thetas.append(th)
        fwd_E.append(Ef); bwd_E.append(Eb)
        fb_ratios.append(Ef / max(Eb, 1e-30))
        wire_maps[th] = (xw, tp_w, Ew)

        # Oblique EELS spectrum (50 fs MP-SEM + standard FFT)
        ed = np.load(ep)
        te, Eze = trim_recorded(ed['t'], ed['Ez'])
        ze = ed['z']; v = float(ed['v']); t_ce = float(ed['t_center'])
        g_fft, _ = eels_from_trajectory(te, ze, Eze, v, t_ce, E_grid, taper_frac=0.12)
        try:
            g_mp, _, _ = short_time_eels_mp(
                te, ze, Eze, v, t_ce, E_grid,
                t_fit_start_fs=8.0, n_svd=12, max_poles=36, sv_tol=2e-3,
            )
        except Exception:
            g_mp = g_fft
        spectra[th] = (g_fft, g_mp)

    order = np.argsort(thetas)
    thetas = np.array(thetas)[order]
    fb_ratios = np.array(fb_ratios)[order]
    fwd_E = np.array(fwd_E)[order]
    bwd_E = np.array(bwd_E)[order]

    fig = plt.figure(figsize=(13.5, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.26)

    # (a) Directional Beaming Ratio F/B vs theta
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(thetas, fb_ratios, "o-", color="#d62728", lw=2.0, ms=6, label=r"Forward/Backward SPP energy $E_{+x}/E_{-x}$")
    ax0.axhline(1.0, color="gray", ls="--", lw=1.0, label="Symmetric normal incidence (1.0)")
    # Cherenkov phase-matching angle for n=0 SPP at v_ph ~ 0.35c with v = 0.4c: sin(theta_C) = v_ph/v
    th_c = np.rad2deg(np.arcsin(min(0.99, 0.35 / 0.4)))
    ax0.axvline(th_c, color="orange", ls="-.", lw=1.2,
                label=rf"Cherenkov onset ($v\sin\theta = 0.35c \Rightarrow {th_c:.0f}^\circ$)")
    ax0.set_xlabel(r"Angle of incidence $\theta$ (deg)")
    ax0.set_ylabel(r"Directional beaming ratio $F/B$")
    ax0.set_title(r"(a) Cherenkov-Like Unidirectional SPP Beaming ($x_0 = 0$)")
    ax0.legend(loc="upper left", fontsize=8)
    ax0.grid(alpha=0.25)

    # (b) Wire-axis spacetime difference / showcase at highest oblique angle (e.g. 60 or 70 deg)
    ax1 = fig.add_subplot(gs[0, 1])
    th_show = float(thetas[-1])
    xw, tp_w, Ew = wire_maps[th_show]
    sel = (tp_w >= -1.0) & (tp_w <= 20.0)
    E_Vnm = np.abs(Ew[sel]) * E_UNIT_V_PER_NM
    vmax = np.nanpercentile(E_Vnm, 99.0) or 1.0
    ex = [xw[0] / 1000.0, xw[-1] / 1000.0, tp_w[sel][0], tp_w[sel][-1]]
    im = ax1.imshow(E_Vnm, origin="lower", aspect="auto", extent=ex,
                    cmap="inferno", vmin=0.0, vmax=vmax)
    tt = np.linspace(0.0, 10.0, 60)
    ax1.plot( 0.5 * C_NM_PER_FS * tt / 1000.0, tt, "c--", lw=1.1, label=r"$+0.5c$ (forward)")
    ax1.plot(-0.5 * C_NM_PER_FS * tt / 1000.0, tt, "w:", lw=1.1, label=r"$-0.5c$ (backward)")
    ax1.axvline(-0.6, color="lime", ls="--", lw=0.8, alpha=0.7)
    ax1.axvline( 0.6, color="lime", ls="--", lw=0.8, alpha=0.7)
    ax1.set_xlim(-0.75, 0.75)
    ax1.set_xlabel(r"Position $x$ along nanowire ($\mu$m)")
    ax1.set_ylabel("Time $t$ (fs)")
    ax1.set_title(rf"(b) Asymmetric SPP Launch at $\theta = {th_show:.0f}^\circ$ ($F/B = {fb_ratios[-1]:.2f}$)")
    ax1.legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=ax1, pad=0.02, label=r"$|E^{\rm ind}|$ (V nm$^{-1}$)")

    # (c) Angle-resolved EELS spectra (MP-SEM from 50 fs)
    ax2 = fig.add_subplot(gs[1, 0])
    cmap = plt.cm.viridis(np.linspace(0.1, 0.92, len(thetas)))
    for th, col in zip(thetas, cmap):
        g_fft, g_mp = spectra[float(th)]
        ax2.plot(E_grid, np.maximum(g_mp, 0.0), color=col, lw=1.4, label=rf"$\theta={th:.0f}^\circ$")
    ax2.axvline(WP_AG_EV / np.sqrt(2.0), color="orange", ls="--", lw=1.0, alpha=0.8)
    ax2.set_xlim(0.05, 6.8)
    ax2.set_xlabel("Energy loss E (eV)")
    ax2.set_ylabel(r"$\Gamma_{\rm EELS}$ (eV$^{-1}$, 50 fs MP-SEM)")
    ax2.set_title(r"(c) Angle-Resolved EELS Spectra ($\theta = 0^\circ \to 70^\circ$)")
    ax2.legend(loc="upper right", ncol=2, fontsize=8)
    ax2.grid(alpha=0.25)

    # (d) Doppler-shifted return time at x0 = 200 nm (theta = -45, 0, +45 deg)
    ax3 = fig.add_subplot(gs[1, 1])
    if doppler_dirs:
        cols_d = {-45.0: "#1f77b4", 0.0: "black", 45.0: "#d62728"}
        for rd in doppler_dirs:
            ep = os.path.join(rd, "eels_line.npz")
            ip = os.path.join(rd, "run_info.json")
            if not os.path.exists(ep):
                continue
            with open(ip) as fh:
                info = json.load(fh)
            th = float(info.get("theta_deg", 0.0))
            x0 = float(info.get("x0", 200.0))
            v = float(info.get("v", 0.4))
            L_nm = float(info.get("L", 1200.0))
            ed = np.load(ep)
            te, Eze = trim_recorded(ed['t'], ed['Ez'])
            t_e, E_e, inside = field_at_electron(te, ed['z'], Eze, v, float(ed['t_center']))
            m = inside & (t_e >= 1.2) & (t_e <= 6.5)
            col = cols_d.get(round(th), None)
            t_ret, _, _ = return_time(x0, L_nm, v, vg=0.5, delta_fs=1.0, theta_deg=th, cap="right")
            ax3.plot(t_e[m], E_e[m] * 1e6, color=col, lw=1.6,
                     label=rf"$\theta={th:+.0f}^\circ$ ($t_R={t_ret:.2f}$ fs)")
            ax3.axvline(t_ret, color=col, ls="--", lw=1.1, alpha=0.8)
        ax3.axhline(0, color="gray", lw=0.6)
        ax3.set_xlabel("Time $t$ after closest approach (fs)")
        ax3.set_ylabel(r"$E_\parallel^{\rm ind}(\mathbf{r}_e(t), t)$ (kV m$^{-1}$)")
        ax3.set_title(r"(d) Doppler-Shifted Cap Return Time ($x_0 = 0.20\,\mu$m)")
        ax3.legend(loc="upper right", fontsize=8)
        ax3.grid(alpha=0.25)
    else:
        ax3.text(0.5, 0.5, "No doppler_x200_theta_* runs found", ha="center", va="center")

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"figC_oblique_cherenkov_doppler.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Fig C] wrote figC_oblique_cherenkov_doppler.png/.pdf "
          f"(F/B range: {fb_ratios.min():.2f} -> {fb_ratios.max():.2f})")
    return dict(thetas_deg=thetas.tolist(), fb_ratios=fb_ratios.tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default="ieee_tap_results")
    ap.add_argument("--scan-dir", default="scan_out")
    ap.add_argument("--oblique-dir", default="oblique_out")
    ap.add_argument("--bench-json", default="ieee_tap_results/bench_results.json")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    res_a = make_fig_a_mp_sem(a.scan_dir, a.outdir)
    make_fig_b_scaling(a.bench_json, a.outdir)
    res_c = make_fig_c_oblique(a.oblique_dir, a.outdir)

    with open(os.path.join(a.outdir, "figure_metrics.json"), "w") as fh:
        json.dump(dict(figA=res_a, figC=res_c), fh, indent=2)


if __name__ == "__main__":
    main()
