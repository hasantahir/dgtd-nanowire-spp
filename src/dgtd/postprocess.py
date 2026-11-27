"""
postprocess.py — make movie frames and the EELS spectrum from solver output.
Runs on the CPU after the GPU job finishes; no re-simulation.

  python -m dgtd.postprocess out/            # frames + spectrum
  python -m dgtd.postprocess out/ --frames   # frames only

Frames use the convention of the paper's movie by default: log10 |E_ind| in
V/nm on a FIXED range of -6 to -3.5. The near field of the wire (about
10^-1.3 V/nm) saturates on purpose, so the much weaker radiated wavefronts
and the plasmon wave packets are visible together.
"""
import numpy as np, os, sys, glob, argparse, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

hbar = 6.582119569e-16
fs   = 1e-15
c    = 299.792458
E_UNIT_V_PER_NM = 1.439964547      # field unit of the solver, in V/nm


def run_info(outdir):
    """Parameters written by the solver (empty dict for older runs)."""
    f = os.path.join(outdir, "run_info.json")
    if os.path.exists(f):
        with open(f) as fh:
            return json.load(fh)
    return {}


def _trim(t, *arrays):
    """Drop unfilled trailing rows (older runs pre-allocated the arrays)."""
    n = len(t)
    while n > 1 and t[n-1] == 0:
        n -= 1
    return (t[:n],) + tuple(a[:n] for a in arrays)


def _snapshots(outdir):
    """Yield (t_fs, x_um, z_um, |E| grid) for every snapshot, oldest format last."""
    planes = sorted(f for f in glob.glob(os.path.join(outdir, "plane_*.npz"))
                    if not f.endswith("plane_coords.npz"))
    if planes:
        co = np.load(os.path.join(outdir, "plane_coords.npz"))
        x, z = co['x']/1000.0, co['z']/1000.0
        for f in planes:
            d = np.load(f)
            yield f, float(d['t_fs']), x, z, np.asarray(d['E'], float)
        return
    slices = sorted(f for f in glob.glob(os.path.join(outdir, "slice_*.npz"))
                    if not f.endswith("slice_coords.npz"))
    if not slices:
        return
    print("NOTE: old-format run (slice_*.npz). These hold only the mesh nodes "
          "near y = 0; the gaps between them are filled by linear "
          "interpolation, which draws polygons that are not in the field. "
          "Re-run the solver for exact plane snapshots.")
    from scipy.interpolate import griddata
    co = np.load(os.path.join(outdir, "slice_coords.npz"))
    xs, zs = co['x']/1000.0, co['z']/1000.0
    x = np.linspace(xs.min(), xs.max(), 900); z = np.linspace(zs.min(), zs.max(), 700)
    GX, GZ = np.meshgrid(x, z)
    for f in slices:
        d = np.load(f)
        g = griddata((xs, zs), np.asarray(d['E'], float), (GX, GZ), method='linear')
        yield f, float(d['t_fs']), x, z, np.nan_to_num(g)


def _wire_outline(ax, R_um, L_um):
    kw = dict(color='w', lw=0.8, alpha=0.9)
    ax.plot([-L_um/2, L_um/2], [R_um, R_um], **kw)
    ax.plot([-L_um/2, L_um/2], [-R_um, -R_um], **kw)
    th = np.linspace(-np.pi/2, np.pi/2, 40)
    ax.plot(L_um/2 + R_um*np.cos(th), R_um*np.sin(th), **kw)
    ax.plot(-L_um/2 - R_um*np.cos(th), R_um*np.sin(th), **kw)


def make_frames(outdir, t_center_fs=None, scale="absolute", vmin=None,
                vmax=None, dyn_range=3.0, xlim=(-1.2, 1.2), zlim=(-0.8, 0.8),
                dpi=130):
    """
    One PNG per snapshot in outdir/frames.

    scale = "absolute": log10 |E_ind| in V/nm, default range [-6, -3.5]
                        (the paper's movie). Same meaning in every frame and
                        between runs.
    scale = "relative": log10 (|E_ind| / peak of the run), range
                        [-dyn_range, 0].
    """
    info = run_info(outdir)
    if t_center_fs is None:
        t_center_fs = info.get("t_center_fs", 2.0)
    e_unit = info.get("e_unit_V_per_nm", E_UNIT_V_PER_NM)
    x0_um = info.get("x0", 360.0)/1000.0
    v = info.get("v", 0.4)
    R_um = info.get("R", 15.0)/1000.0; L_um = info.get("L", 1200.0)/1000.0
    ext = info.get("half_extent_nm"); pml = info.get("pml_nm", 300.0)

    n_snap = len(glob.glob(os.path.join(outdir, "plane_*.npz"))) - 1
    if n_snap <= 0:
        n_snap = len(glob.glob(os.path.join(outdir, "slice_*.npz"))) - 1
    if n_snap <= 0:
        print("no snapshots found in", outdir); return
    print(f"{n_snap} snapshots; closest approach at {t_center_fs} fs")
    os.makedirs(os.path.join(outdir, "frames"), exist_ok=True)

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

    for f, t_fs, x, z, E in _snapshots(outdir):
        tp = t_fs - t_center_fs
        # exact zeros (field not yet arrived) are drawn as the bottom colour
        L = np.log10(np.maximum(E, 1e-300)) + offset
        fig, ax = plt.subplots(figsize=(10, 6.6*(zlim[1]-zlim[0])/(xlim[1]-xlim[0])+1.2))
        im = ax.imshow(L, origin='lower', extent=[x[0], x[-1], z[0], z[-1]],
                       cmap='viridis', vmin=lo, vmax=hi, interpolation='bilinear')
        if ext:                                   # physical region (inside PML)
            px, pz = (ext[0]-pml)/1000.0, (ext[2]-pml)/1000.0
            ax.add_patch(plt.Rectangle((-px, -pz), 2*px, 2*pz, fill=False,
                                       edgecolor='w', ls='--', lw=0.7, alpha=0.6))
        _wire_outline(ax, R_um, L_um)
        z_e = v*c*tp/1000.0                       # electron, closest approach at t=0
        if zlim[0] <= z_e <= zlim[1]:
            ax.plot(x0_um, z_e, 'o', color='red', ms=5, zorder=5)
        ax.set_xlim(*xlim); ax.set_ylim(*zlim); ax.set_aspect('equal')
        ax.set_xlabel('x (µm)'); ax.set_ylabel('z (µm)')
        ax.set_title(f't = {tp:+.2f} fs')
        cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.03)
        cb.set_label(label)
        tag = os.path.basename(f).split("_")[-1].replace(".npz", "")
        fig.savefig(os.path.join(outdir, "frames", f"f_{tag}.png"),
                    dpi=dpi, bbox_inches='tight')
        plt.close(fig)
    print("frames written to", os.path.join(outdir, "frames"))


def eels_spectrum(outdir, emin=0.5, emax=4.0, ne=800, taper_frac=0.35):
    """
    Paper Eq. (3)/(5):
        eta(w) = (e/2 pi w) INT dz Ez_ind(z,w) exp(-i w (z - z0)/v)
        Gamma_EELS(w) = (2/hbar) Re[eta(w)]

    TWO corrections over the naive transform:

    * TIME ORIGIN. The paper sets t = 0 at the electron's closest approach and
      z0 = its position then. The solver records t from the START of the run,
      with closest approach at t_center. Using the raw t in the time-FT leaves
      a phase exp(i w t_center) that ROTATES the complex eta, mixing Im into
      Re -- which makes Gamma swing negative. Gamma_EELS is a loss probability
      and must be non-negative, so a sign-alternating spectrum is the signature
      of exactly this error.

    * TAIL TAPER. A finite time window truncates the still-ringing plasmon,
      producing Gibbs ringing at roughly the resolution scale
      (2 pi hbar / T ~ 0.17 eV for T = 25 fs). A one-sided taper on the tail
      suppresses it; taper_frac=0 disables.
    """
    d = np.load(os.path.join(outdir, "eels_line.npz"))
    zl = d['z']; v = float(d['v'])
    t, Ez = _trim(d['t'], d['Ez'])
    t_c = float(d['t_center']) if 't_center' in d.files else 0.0
    if t_c == 0.0:
        print("  NOTE: no t_center in file (older run) -- spectrum phase may be "
              "rotated; re-run the solver to record it.")
    tp = t - t_c                                  # time from closest approach
    dt = tp[1]-tp[0]; dz = zl[1]-zl[0]

    W = np.ones(len(tp))
    if taper_frac > 0:
        k = int(taper_frac*len(tp))
        if k > 1:
            W[-k:] = 0.5*(1+np.cos(np.pi*np.arange(k)/k))
    Ezw_in = Ez*W[:, None]

    E_eV = np.linspace(emin, emax, ne)
    om = (E_eV/hbar)*fs/c
    spec = np.zeros(ne)
    for i, w in enumerate(om):
        Ezw = (Ezw_in*np.exp(1j*w*tp)[:, None]).sum(axis=0)*dt
        eta = (Ezw*np.exp(-1j*w*zl/v)).sum()*dz
        spec[i] = np.real(eta)/max(w, 1e-12)
    m = np.max(np.abs(spec)) or 1.0
    spec = spec/m

    neg = np.mean(spec < 0)
    print(f"EELS: {neg*100:.0f}% of the spectrum is negative "
          f"({'OK - residual ringing' if neg < 0.15 else 'HIGH - see notes'})")

    np.savez(os.path.join(outdir, "eels_spectrum.npz"), E_eV=E_eV, spec=spec)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(E_eV, spec, lw=1.8)
    ax.axhline(0, color='k', lw=0.6, alpha=0.5)
    ax.set_xlabel('Energy loss (eV)'); ax.set_ylabel(r'$\Gamma_{\rm EELS}$ (arb.)')
    ax.set_xlim(emin, emax); ax.grid(alpha=0.3)
    fig.savefig(os.path.join(outdir, "eels_spectrum.png"),
                dpi=200, bbox_inches='tight')
    plt.close(fig)

    # --- trajectory space-time map (along z). NOTE: the induced field is
    # geometrically peaked where the trajectory passes the wire (z ~ 0), so a
    # vertical stripe here is EXPECTED and says nothing about propagation.
    fig, ax = plt.subplots(figsize=(8, 5))
    ex = [zl.min()/1000, zl.max()/1000, tp.min()/c, tp.max()/c]
    ax.imshow(np.abs(Ez), aspect='auto', origin='lower', extent=ex, cmap='inferno')
    ax.set_xlabel('z (µm)'); ax.set_ylabel('t (fs, from closest approach)')
    ax.set_title(r'$|E_z^{\rm ind}|$ along the electron trajectory'
                 '\n(vertical stripe at z~0 is geometric, not a defect)')
    fig.savefig(os.path.join(outdir, "eels_spacetime.png"), dpi=180,
                bbox_inches='tight')
    plt.close(fig)


def wire_spacetime(outdir, vg_ref=0.5):
    """
    Paper Fig. 2(f): |E| on a line PARALLEL to the wire, vs time. This is the
    cut that reveals SPP propagation -- wave packets leave the excitation point
    and travel along x at the group velocity, reflecting off the end caps.
    A reference line at vg_ref*c is overlaid for slope comparison.
    """
    f = os.path.join(outdir, "wire_line.npz")
    if not os.path.exists(f):
        print("  (no wire_line.npz -- re-run the solver to record the "
              "wire-axis probe)")
        return
    d = np.load(f)
    x = d['x']
    t, E = _trim(d['t'], d['E'])
    t_c = float(d['t_center']) if 't_center' in d.files else 0.0
    tp = (t - t_c)/c

    L = np.log10(np.abs(E) + 1e-18)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ex = [x.min()/1000, x.max()/1000, tp.min(), tp.max()]
    vmax = np.nanpercentile(L, 99.5)
    im = ax.imshow(L, aspect='auto', origin='lower', extent=ex,
                   cmap='inferno', vmin=vmax-3.0, vmax=vmax)
    # group-velocity reference from the excitation point
    x0 = run_info(outdir).get("x0", 360.0)/1000.0
    tt = np.linspace(0, tp.max(), 50)
    for sgn in (+1, -1):
        ax.plot(x0 + sgn*vg_ref*c*tt/1000.0, tt, 'w--', lw=1.0, alpha=0.7)
    ax.axvline(-0.6, color='cyan', lw=0.8, alpha=0.6)
    ax.axvline( 0.6, color='cyan', lw=0.8, alpha=0.6)
    ax.set_xlim(x.min()/1000, x.max()/1000)
    ax.set_xlabel('x along the wire (µm)')
    ax.set_ylabel('t (fs, from closest approach)')
    ax.set_title(f'|E| beside the wire — dashed = {vg_ref}c reference, '
                 'cyan = end caps')
    fig.colorbar(im, ax=ax, pad=0.02, fraction=0.03,
                 label=r'$\log_{10}|E|$')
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
                    help="fs of closest approach (default: read from "
                         "run_info.json; 2.0 for older runs)")
    ap.add_argument("--scale", choices=["absolute", "relative"],
                    default="absolute",
                    help="absolute: log10|E| in V/nm (paper's movie); "
                         "relative: normalised to the run peak")
    ap.add_argument("--vmin", type=float, default=None,
                    help="bottom of the colour scale (absolute default -6)")
    ap.add_argument("--vmax", type=float, default=None,
                    help="top of the colour scale (absolute default -3.5)")
    ap.add_argument("--dyn-range", type=float, default=3.0,
                    help="decades shown in --scale relative")
    ap.add_argument("--xlim", type=float, nargs=2, default=(-1.2, 1.2))
    ap.add_argument("--zlim", type=float, nargs=2, default=(-0.8, 0.8))
    a = ap.parse_args()
    do_all = not (a.frames or a.spectrum)
    if a.frames or do_all:
        make_frames(a.outdir, t_center_fs=a.t_center, scale=a.scale,
                    vmin=a.vmin, vmax=a.vmax, dyn_range=a.dyn_range,
                    xlim=tuple(a.xlim), zlim=tuple(a.zlim))
    if a.spectrum or do_all:
        eels_spectrum(a.outdir)
        wire_spacetime(a.outdir)
