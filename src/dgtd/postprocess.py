"""
postprocess.py — make movie frames, physical EELS spectrum (eV^-1),
signed trajectory space-time map (Fig. 2e), field on the electron (Fig. S8b),
and wire-axis space-time map (Fig. 2f) from single-run solver output.
Runs on the CPU after the GPU job finishes; no re-simulation.

  python -m dgtd.postprocess out/            # frames + spectrum + probes
  python -m dgtd.postprocess out/ --frames   # frames only
  python -m dgtd.postprocess out/ --spectrum # spectrum + space-time maps

For multi-trajectory scans (Fig. 2h-i and Fig. 3g-k), run:
  python -m dgtd.analysis scan_out/
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .analysis import (
    C_NM_PER_FS,
    E_UNIT_V_PER_NM,
    WP_AG_EV,
    eels_from_trajectory,
    excitation_amplitude_time,
    field_at_electron,
    return_time,
    trim_recorded,
)

c = C_NM_PER_FS


def run_info(outdir):
    """Parameters written by the solver (empty dict for older runs)."""
    f = os.path.join(outdir, "run_info.json")
    if os.path.exists(f):
        with open(f) as fh:
            return json.load(fh)
    return {}


def _snapshots(outdir):
    """Yield (path, t_fs, x_um, z_um, |E| grid) for every snapshot."""
    planes = sorted(f for f in glob.glob(os.path.join(outdir, "plane_*.npz"))
                    if not f.endswith("plane_coords.npz"))
    if planes:
        co = np.load(os.path.join(outdir, "plane_coords.npz"))
        x, z = co['x'] / 1000.0, co['z'] / 1000.0
        for f in planes:
            d = np.load(f)
            yield f, float(d['t_fs']), x, z, np.asarray(d['E'], float)
        return
    slices = sorted(f for f in glob.glob(os.path.join(outdir, "slice_*.npz"))
                    if not f.endswith("slice_coords.npz"))
    if not slices:
        return
    print("NOTE: old-format run (slice_*.npz). Re-run the solver for exact plane snapshots.")
    from scipy.interpolate import griddata
    co = np.load(os.path.join(outdir, "slice_coords.npz"))
    xs, zs = co['x'] / 1000.0, co['z'] / 1000.0
    x = np.linspace(xs.min(), xs.max(), 900); z = np.linspace(zs.min(), zs.max(), 700)
    GX, GZ = np.meshgrid(x, z)
    for f in slices:
        d = np.load(f)
        g = griddata((xs, zs), np.asarray(d['E'], float), (GX, GZ), method='linear')
        yield f, float(d['t_fs']), x, z, np.nan_to_num(g)


def _wire_outline(ax, R_um, L_um):
    """Hemispherically capped wire of total tip-to-tip length L_um."""
    kw = dict(color='w', lw=0.8, alpha=0.9)
    hc = max(0.0, 0.5 * L_um - R_um)
    ax.plot([-hc, hc], [R_um, R_um], **kw)
    ax.plot([-hc, hc], [-R_um, -R_um], **kw)
    th = np.linspace(-np.pi / 2, np.pi / 2, 40)
    ax.plot(hc + R_um * np.cos(th), R_um * np.sin(th), **kw)
    ax.plot(-hc - R_um * np.cos(th), R_um * np.sin(th), **kw)


def _draw_electron_trajectory(ax, tp, v, x0_um, theta_deg, xlim, zlim):
    """Plot the (possibly oblique) electron trajectory guide and live marker."""
    th = np.deg2rad(float(theta_deg or 0.0))
    sin_th, cos_th = float(np.sin(th)), float(np.cos(th))
    # Subtle dotted trajectory line across the viewport
    s_span = np.array([-3.0, 3.0])
    ax.plot(x0_um + s_span * sin_th, s_span * cos_th,
            color='red', ls=':', lw=0.9, alpha=0.55, zorder=4)
    # Exact moving electron position r_e(t) = (x0 + s_e sin(th), s_e cos(th))
    s_e = v * c * tp / 1000.0
    x_e = x0_um + s_e * sin_th
    z_e = s_e * cos_th
    if xlim[0] <= x_e <= xlim[1] and zlim[0] <= z_e <= zlim[1]:
        ax.plot(x_e, z_e, 'o', color='red', ms=5.5, mec='white', mew=0.6, zorder=5)


def _render_plane_frame(args):
    """Top-level picklable worker for parallel PNG frame rendering."""
    (f, x, z, out_png, t_center_fs, lo, hi, offset, label,
     ext, pml, R_um, L_um, v, x0_um, theta_deg, xlim, zlim, dpi) = args
    d = np.load(f)
    t_fs = float(d['t_fs'])
    E = np.asarray(d['E'], float)
    tp = t_fs - t_center_fs
    L = np.log10(np.maximum(E, 1e-300)) + offset
    fig, ax = plt.subplots(figsize=(10, 6.6 * (zlim[1] - zlim[0]) / (xlim[1] - xlim[0]) + 1.2))
    im = ax.imshow(L, origin='lower', extent=[x[0], x[-1], z[0], z[-1]],
                   cmap='viridis', vmin=lo, vmax=hi, interpolation='bilinear')
    if ext:
        px, pz = (ext[0] - pml) / 1000.0, (ext[2] - pml) / 1000.0
        ax.add_patch(plt.Rectangle((-px, -pz), 2 * px, 2 * pz, fill=False,
                                   edgecolor='w', ls='--', lw=0.7, alpha=0.6))
    _wire_outline(ax, R_um, L_um)
    _draw_electron_trajectory(ax, tp, v, x0_um, theta_deg, xlim, zlim)
    ax.set_xlim(*xlim); ax.set_ylim(*zlim); ax.set_aspect('equal')
    ax.set_xlabel('x (µm)'); ax.set_ylabel('z (µm)')
    title = f't = {tp:+.2f} fs'
    if theta_deg is not None:
        title += rf'  ($\theta = {theta_deg:.0f}^\circ$)'
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.03)
    cb.set_label(label)
    fig.savefig(out_png, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def make_frames(outdir, t_center_fs=None, scale="absolute", vmin=None,
                vmax=None, dyn_range=3.0, xlim=(-1.2, 1.2), zlim=(-0.8, 0.8),
                dpi=130, workers=0):
    """
    One PNG per snapshot in outdir/frames.

    scale = "absolute": log10 |E_ind| in V/nm, default range [-6, -3.5]
                        (matches the paper's Movie_DGTD.mp4).
    scale = "relative": log10 (|E_ind| / peak of the run), range [-dyn_range, 0].
    workers           : CPU processes for rendering (0 = auto up to 16 cores).
    """
    info = run_info(outdir)
    if t_center_fs is None:
        t_center_fs = info.get("t_center_fs", 15.0)
    e_unit = info.get("e_unit_V_per_nm", E_UNIT_V_PER_NM)
    x0_um = info.get("x0", 360.0) / 1000.0
    theta_deg = float(info["theta_deg"]) if "theta_deg" in info else None
    v = info.get("v", 0.4)
    R_um = info.get("R", 15.0) / 1000.0
    L_um = info.get("L", 1200.0) / 1000.0
    ext = info.get("half_extent_nm")
    pml = info.get("pml_nm", 300.0)

    planes = sorted(f for f in glob.glob(os.path.join(outdir, "plane_*.npz"))
                    if not f.endswith("plane_coords.npz"))
    n_snap = len(planes)
    if n_snap <= 0:
        n_snap = len(glob.glob(os.path.join(outdir, "slice_*.npz"))) - 1
    if n_snap <= 0:
        print("no snapshots found in", outdir)
        return
    print(f"{n_snap} snapshots; closest approach at {t_center_fs} fs")
    frames_dir = os.path.join(outdir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    if scale == "absolute":
        lo = -6.0 if vmin is None else vmin
        hi = -3.5 if vmax is None else vmax
        offset = np.log10(e_unit)
        label = r'$\log_{10}\,|E^{\rm ind}|$ (V nm$^{-1}$)'
    else:
        peak = max(float(np.percentile(E[E > 0], 99.99)) if (E > 0).any() else 0.0
                   for _, _, _, _, E in _snapshots(outdir)) or 1.0
        hi = 0.0 if vmax is None else vmax
        lo = hi - dyn_range if vmin is None else vmin
        offset = -np.log10(peak)
        label = r'$\log_{10}\,|E^{\rm ind}| / |E^{\rm ind}|_{\rm peak}$'
    print(f"colour range [{lo}, {hi}] ({scale}), identical on every frame")

    if workers <= 0:
        workers = min(os.cpu_count() or 1, 16)

    if planes and workers > 1 and len(planes) >= 4:
        co = np.load(os.path.join(outdir, "plane_coords.npz"))
        x, z = co['x'] / 1000.0, co['z'] / 1000.0
        tasks = []
        for f in planes:
            tag = os.path.basename(f).split("_")[-1].replace(".npz", "")
            out_png = os.path.join(frames_dir, f"f_{tag}.png")
            tasks.append((f, x, z, out_png, t_center_fs, lo, hi, offset, label,
                          ext, pml, R_um, L_um, v, x0_um, theta_deg, xlim, zlim, dpi))
        print(f"rendering {len(tasks)} frames across {workers} CPU workers")
        with ProcessPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_render_plane_frame, tasks))
    else:
        for f, t_fs, x, z, E in _snapshots(outdir):
            tp = t_fs - t_center_fs
            L = np.log10(np.maximum(E, 1e-300)) + offset
            fig, ax = plt.subplots(figsize=(10, 6.6 * (zlim[1] - zlim[0]) / (xlim[1] - xlim[0]) + 1.2))
            im = ax.imshow(L, origin='lower', extent=[x[0], x[-1], z[0], z[-1]],
                           cmap='viridis', vmin=lo, vmax=hi, interpolation='bilinear')
            if ext:
                px, pz = (ext[0] - pml) / 1000.0, (ext[2] - pml) / 1000.0
                ax.add_patch(plt.Rectangle((-px, -pz), 2 * px, 2 * pz, fill=False,
                                           edgecolor='w', ls='--', lw=0.7, alpha=0.6))
            _wire_outline(ax, R_um, L_um)
            _draw_electron_trajectory(ax, tp, v, x0_um, theta_deg or 0.0, xlim, zlim)
            ax.set_xlim(*xlim); ax.set_ylim(*zlim); ax.set_aspect('equal')
            ax.set_xlabel('x (µm)'); ax.set_ylabel('z (µm)')
            title = f't = {tp:+.2f} fs'
            if theta_deg is not None:
                title += rf'  ($\theta = {theta_deg:.0f}^\circ$)'
            ax.set_title(title)
            cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.03)
            cb.set_label(label)
            tag = os.path.basename(f).split("_")[-1].replace(".npz", "")
            fig.savefig(os.path.join(frames_dir, f"f_{tag}.png"),
                        dpi=dpi, bbox_inches='tight')
            plt.close(fig)
    print("frames written to", frames_dir)


def eels_spectrum(outdir, emin=0.05, emax=7.5, ne=1000, taper_frac=0.12):
    """
    Compute and plot:
      1. eels_spectrum.png  — physical Gamma_EELS(E) in eV^-1 (Paper Eq. 5,
                              SI Fig. S3c / S5d), covering j=1 (~0.3 eV) up to
                              the surface plasmon limit hbar*wp/sqrt(2) = 6.48 eV
      2. eels_spacetime.png — signed Ez_ind(z, t) with electron trajectory line
                              (Paper Fig. 2e & SI Fig. S8a)
      3. electron_field.png — Ez_ind(z_e(t), t) acting on the moving electron
                              with return-time marker t_1 + t_2 (SI Fig. S8b-c)
    """
    info = run_info(outdir)
    d = np.load(os.path.join(outdir, "eels_line.npz"))
    zl = d['z']; v = float(d['v'])
    x0 = float(d['x0']) if 'x0' in d.files else float(info.get("x0", 360.0))
    L_nm = float(info.get("L", 1200.0))
    t, Ez = trim_recorded(d['t'], d['Ez'])
    t_c = float(d['t_center']) if 't_center' in d.files else 0.0
    if t_c == 0.0:
        print("  NOTE: no t_center in file (older run) -- spectrum phase may be "
              "rotated; re-run the solver to record it.")

    # Restrict z integral strictly to the physical domain (exclude PML even for older runs)
    ext = info.get("half_extent_nm")
    pml = info.get("pml_nm", 300.0)
    z_phys = (ext[2] - pml) if ext else None

    E_eV = np.linspace(emin, emax, ne)
    gamma_eV, eta_code = eels_from_trajectory(
        t, zl, Ez, v, t_c, E_eV, taper_frac=taper_frac, z_max_nm=z_phys)

    t_eta = np.linspace(0.0, 25.0, 400)
    eta_r_t = excitation_amplitude_time(E_eV, gamma_eV, t_eta)

    neg = np.mean(gamma_eV < 0)
    print(f"EELS: peak Gamma = {gamma_eV.max():.4f} eV^-1 at "
          f"E = {E_eV[int(np.argmax(gamma_eV))]:.3f} eV; "
          f"{neg*100:.1f}% negative "
          f"({'OK' if neg < 0.15 else 'HIGH - check run length / t_center'})")

    np.savez(os.path.join(outdir, "eels_spectrum.npz"),
             E_eV=E_eV, w_over_wp=E_eV / WP_AG_EV,
             Gamma_per_eV=gamma_eV, spec=gamma_eV,
             eta_code=eta_code, t_eta_fs=t_eta, eta_r_t=eta_r_t)

    # --- 1. Physical EELS spectrum (eV^-1)
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.plot(E_eV, gamma_eV, lw=1.6)
    ax.axhline(0, color='k', lw=0.6, alpha=0.5)
    e_sp = WP_AG_EV / np.sqrt(2.0)
    if emin <= e_sp <= emax:
        ax.axvline(e_sp, color='orange', ls='--', lw=1.1,
                   label=rf'$\hbar\omega_p/\sqrt{{2}} = {e_sp:.2f}$ eV')
        ax.legend(loc='upper right')
    ax.set_xlabel('Energy loss (eV)')
    ax.set_ylabel(r'$\Gamma_{\rm EELS}$ (eV$^{-1}$)')
    ax.set_xlim(emin, emax)
    ax.grid(alpha=0.3)
    ax_top = ax.twiny()
    ax_top.set_xlim(emin / WP_AG_EV, emax / WP_AG_EV)
    ax_top.set_xlabel(r'$\omega / \omega_p$')
    fig.savefig(os.path.join(outdir, "eels_spectrum.png"),
                dpi=200, bbox_inches='tight')
    plt.close(fig)

    # --- 2. Signed trajectory space-time map Ez_ind(z, t) (Paper Fig. 2e / S8a)
    tp_fs = (t - t_c) / c
    Ez_V_per_um = Ez * E_UNIT_V_PER_NM * 1e3            # V/nm -> V/um
    sel_t = (tp_fs >= -12.0) & (tp_fs <= 25.0)
    if not sel_t.any():
        sel_t = np.ones(len(tp_fs), dtype=bool)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    M = Ez_V_per_um[sel_t].T                            # (nz, nt) -> x=time, y=z like Fig. 2e
    lim = np.nanpercentile(np.abs(M), 98.5) or 1.0
    ex = [tp_fs[sel_t][0], tp_fs[sel_t][-1], zl[0] / 1000.0, zl[-1] / 1000.0]
    im = ax.imshow(M, aspect='auto', origin='lower', extent=ex,
                   cmap='RdBu_r', vmin=-lim, vmax=lim)
    tt_e = np.linspace(tp_fs[sel_t][0], tp_fs[sel_t][-1], 200)
    zz_e = v * c * tt_e / 1000.0
    in_z = (zz_e >= zl[0] / 1000.0) & (zz_e <= zl[-1] / 1000.0)
    ax.plot(tt_e[in_z], zz_e[in_z], 'k:', lw=1.8, label=r'$z_e(t) = v t$')
    ax.set_xlabel('Time (fs, from closest approach)')
    ax.set_ylabel('z (µm)')
    ax.set_title(r'$E_z^{\rm ind}(z, t)$ along electron trajectory (Paper Fig. 2e)')
    ax.legend(loc='upper left')
    fig.colorbar(im, ax=ax, pad=0.02, label=r'$E_z^{\rm ind}$ (V $\mu$m$^{-1}$)')
    fig.savefig(os.path.join(outdir, "eels_spacetime.png"), dpi=180,
                bbox_inches='tight')
    plt.close(fig)

    # --- 3. Induced field acting ON the moving electron (Paper Fig. S8b-c)
    theta_deg = float(d['theta_deg']) if 'theta_deg' in d.files else float(info.get("theta_deg", 0.0))
    t_e_fs, Ez_e_V_per_nm, inside = field_at_electron(t, zl, Ez, v, t_c)
    if inside.any():
        Ez_e_V_per_um = Ez_e_V_per_nm * 1e3
        t_ret, _, _ = return_time(x0, L_nm, v, vg=0.5, delta_fs=1.0, theta_deg=theta_deg)
        fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.0))
        m1 = inside & (t_e_fs >= -1.5) & (t_e_fs <= 5.5)
        axes[0].plot(t_e_fs[m1], Ez_e_V_per_um[m1], lw=1.5)
        axes[0].axhline(0, color='k', lw=0.6, alpha=0.5)
        axes[0].axvline(t_ret, color='magenta', ls='--', lw=1.1,
                        label=rf'return time $t_1+t_2 \approx {t_ret:.2f}$ fs')
        axes[0].set_ylabel(r'$E_z^{\rm ind}(z_e(t), t)$ (V $\mu$m$^{-1}$)')
        axes[0].set_title(f'Field acting on electron (v={v}c, x0={x0/1000:.2f} µm)')
        axes[0].legend(loc='upper right'); axes[0].grid(alpha=0.3)

        m2 = inside & (t_e_fs >= 0.5) & (t_e_fs <= 5.5)
        if m2.any():
            axes[1].plot(t_e_fs[m2], Ez_e_V_per_um[m2], lw=1.5)
            axes[1].axhline(0, color='k', lw=0.6, alpha=0.5)
            axes[1].axvline(t_ret, color='magenta', ls='--', lw=1.1)
            axes[1].set_xlabel('t (fs, from closest approach)')
            axes[1].set_ylabel(r'$E_z^{\rm ind}$ (V $\mu$m$^{-1}$, zoom)')
            axes[1].grid(alpha=0.3)
        fig.savefig(os.path.join(outdir, "electron_field.png"), dpi=180,
                    bbox_inches='tight')
        plt.close(fig)


def wire_spacetime(outdir, vg_ref=0.5):
    """
    Paper Fig. 2(f): |E| on a line parallel to the wire vs time.
    Plots both linear scale (as in Paper Fig. 2f / Fig. S6) and log10 scale.
    """
    f = os.path.join(outdir, "wire_line.npz")
    if not os.path.exists(f):
        print("  (no wire_line.npz -- re-run the solver to record the wire-axis probe)")
        return
    d = np.load(f)
    x = d['x']
    t, E = trim_recorded(d['t'], d['E'])
    t_c = float(d['t_center']) if 't_center' in d.files else 0.0
    tp = (t - t_c) / c
    info = run_info(outdir)
    x0 = float(d['x0']) / 1000.0 if 'x0' in d.files else info.get("x0", 360.0) / 1000.0
    L_half = 0.5 * info.get("L", 1200.0) / 1000.0

    sel = (tp >= -1.0) & (tp <= min(25.0, tp.max()))
    if not sel.any():
        sel = np.ones(len(tp), dtype=bool)
    tp_s = tp[sel]
    E_s = np.abs(E[sel]) * E_UNIT_V_PER_NM
    L_s = np.log10(np.maximum(E_s, 1e-18))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    ex = [x.min() / 1000.0, x.max() / 1000.0, tp_s[0], tp_s[-1]]

    vmax_lin = np.nanpercentile(E_s, 99.0) or 1.0
    im0 = axes[0].imshow(E_s, aspect='auto', origin='lower', extent=ex,
                         cmap='viridis', vmin=0.0, vmax=vmax_lin)
    fig.colorbar(im0, ax=axes[0], pad=0.02, label=r'$|E^{\rm ind}|$ (V nm$^{-1}$)')
    axes[0].set_title(f'Linear scale (Paper Fig. 2f) — dashed = {vg_ref}c')

    vmax_log = np.nanpercentile(L_s, 99.5)
    im1 = axes[1].imshow(L_s, aspect='auto', origin='lower', extent=ex,
                         cmap='inferno', vmin=vmax_log - 3.0, vmax=vmax_log)
    fig.colorbar(im1, ax=axes[1], pad=0.02, label=r'$\log_{10}|E^{\rm ind}|$ (V nm$^{-1}$)')
    axes[1].set_title(f'Log scale — cyan = caps (±{L_half:.2f} µm)')

    tt = np.linspace(0.0, tp_s[-1], 60)
    for ax in axes:
        for sgn in (+1, -1):
            ax.plot(x0 + sgn * vg_ref * c * tt / 1000.0, tt, 'r--', lw=1.2, alpha=0.8)
        ax.axvline(-L_half, color='cyan', ls='--', lw=0.9, alpha=0.7)
        ax.axvline( L_half, color='cyan', ls='--', lw=0.9, alpha=0.7)
        ax.set_xlim(x.min() / 1000.0, x.max() / 1000.0)
        ax.set_xlabel('x along the wire (µm)')
    axes[0].set_ylabel('t (fs, from closest approach)')
    fig.savefig(os.path.join(outdir, "wire_spacetime.png"), dpi=180,
                bbox_inches='tight')
    plt.close(fig)
    print("wire-axis space-time map written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--frames", action="store_true")
    ap.add_argument("--spectrum", action="store_true")
    ap.add_argument("--t-center", type=float, default=None,
                    help="fs of closest approach (default: read from run_info.json)")
    ap.add_argument("--scale", choices=["absolute", "relative"],
                    default="absolute")
    ap.add_argument("--vmin", type=float, default=None)
    ap.add_argument("--vmax", type=float, default=None)
    ap.add_argument("--dyn-range", type=float, default=3.0)
    ap.add_argument("--xlim", type=float, nargs=2, default=(-1.2, 1.2))
    ap.add_argument("--zlim", type=float, nargs=2, default=(-0.8, 0.8))
    ap.add_argument("--emin", type=float, default=0.05)
    ap.add_argument("--emax", type=float, default=7.5)
    ap.add_argument("--ne", type=int, default=1000)
    ap.add_argument("--taper", type=float, default=0.12)
    ap.add_argument("--workers", type=int, default=0,
                    help="CPU workers for frame rendering (0 = auto, 1 = sequential)")
    a = ap.parse_args()
    do_all = not (a.frames or a.spectrum)
    if a.frames or do_all:
        make_frames(a.outdir, t_center_fs=a.t_center, scale=a.scale,
                    vmin=a.vmin, vmax=a.vmax, dyn_range=a.dyn_range,
                    xlim=tuple(a.xlim), zlim=tuple(a.zlim), workers=a.workers)
    if a.spectrum or do_all:
        eels_spectrum(a.outdir, emin=a.emin, emax=a.emax, ne=a.ne,
                      taper_frac=a.taper)
        wire_spacetime(a.outdir)
