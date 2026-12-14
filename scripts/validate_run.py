"""
validate_run.py — realistic short run + automatic physics checks.

Run this BEFORE the full run. It simulates from the start (electron 1.2 um
away, field faded in over 5 fs) through closest approach (10 fs) to 3 fs
after it, which is enough to see the plasmon launch and the first radiated
wavefronts, then checks the result against the physics and against the
paper's movie.

    python scripts/validate_run.py                    # uses paper_mesh.msh
    python scripts/validate_run.py mymesh.msh --after 3

Checks (exit status non-zero if a [FAIL] occurs):
  1. field finite everywhere
  2. field bounded: no runaway growth
  3. excitation peaks near closest approach, not at the end
  4. no post-peak growth; late-time ring-down
  5. quiet start: before the electron is near, the induced field stays far
     below its peak (the old abrupt start failed this)
  6. field localised on the wire in the last snapshot
Comparisons with the paper's movie (reported, not pass/fail):
  7. spacing of the radiated wavefronts (reference: 0.104 um in |E|)
  8. speed of the plasmon front along the wire (reference: ~0.5c)
"""
import numpy as np, subprocess, sys, os, glob, argparse, json

C = 299.792458


def run(mesh, fs, outdir, extra):
    cmd = [sys.executable, "-m", "dgtd.solver", mesh,
           "--total-fs", str(fs), "--outdir", outdir, "--snap-fs", "0.25"] + extra
    print("running:", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, text=True)
    if p.returncode != 0:
        print("solver exited non-zero"); sys.exit(1)


def _trim(t, *a):
    n = len(t)
    while n > 1 and t[n-1] == 0:
        n -= 1
    return (t[:n],) + tuple(x[:n] for x in a)


def ring_spacing(E, x, z, x0, t_after):
    """Median spacing of |E| minima along rays from the impact point (um)."""
    from scipy.signal import find_peaks
    from scipy.interpolate import RegularGridInterpolator
    L = np.log10(np.maximum(E, 1e-300))
    f = RegularGridInterpolator((z, x), L, bounds_error=False, fill_value=np.nan)
    r_front = C*t_after/1000.0
    sp = []
    for ang in (60, 90, 120):
        a = np.deg2rad(ang)
        rs = np.linspace(0.06, min(r_front, 0.55), 600)
        prof = f(np.stack([rs*np.sin(a), x0 + rs*np.cos(a)], 1))
        ok = np.isfinite(prof)
        if ok.sum() < 50:
            continue
        pk, _ = find_peaks(-prof[ok], prominence=0.15, distance=10)
        m = rs[ok][pk]
        if len(m) >= 3:
            sp.extend(np.diff(m))
    return (float(np.median(sp)), len(sp)) if sp else (None, 0)


def front_speed(t, x, E, x0, t_c):
    """Speed (in c) of the leftward plasmon front on the wire-axis probe."""
    tp = (t - t_c)/C
    sel = (tp > 0.3) & (tp < (x0 + 600.0)/(0.5*C) - 0.3)
    xs, ts = [], []
    left = x < x0
    for i in np.where(sel)[0]:
        e = E[i, left]
        if e.max() <= 0:
            continue
        above = np.where(e > 0.03*e.max())[0]
        if above.size:
            xs.append(x[left][above[0]]); ts.append(tp[i])
    if len(ts) < 5:
        return None
    slope = np.polyfit(ts, xs, 1)[0]                     # nm per fs
    return -slope/C


def check(outdir):
    ok = True
    def good(m): print(f"  [ok]   {m}")
    def bad(m):
        nonlocal ok; ok = False; print(f"  [FAIL] {m}")
    def note(m): print(f"  [note] {m}")

    info = {}
    if os.path.exists(os.path.join(outdir, "run_info.json")):
        info = json.load(open(os.path.join(outdir, "run_info.json")))
    t_center_fs = info.get("t_center_fs", 2.0)
    ramp_fs = info.get("ramp_fs", 0.0)
    x0 = info.get("x0", 360.0)

    d = np.load(os.path.join(outdir, "eels_line.npz"))
    t, Ez = _trim(d['t'], d['Ez'])
    tf = t/C - t_center_fs                       # fs from closest approach
    amp = np.abs(Ez).max(axis=1)

    print(f"\n--- physics checks (closest approach at {t_center_fs} fs) ---")
    if np.all(np.isfinite(Ez)): good("all recorded values finite")
    else:                       bad("NaN/Inf present in the recorded field")

    if amp.max() <= 0:
        bad("field is identically zero - nothing was excited"); return False
    m = len(amp); q = max(2, m//5)
    late, prev = amp[-q:].mean(), amp[-2*q:-q].mean()
    if late > 1.5*max(prev, 1e-30) and int(np.argmax(amp)) >= m - q:
        bad(f"envelope still rising at the end ({prev:.3e} -> {late:.3e}) "
            "- exponential blow-up")
    else:
        good(f"field bounded: peak {amp.max():.3e}, end-of-run {late/amp.max():.3f} x peak")

    i_pk = int(np.argmax(amp)); t_pk = tf[i_pk]
    if abs(t_pk) < 1.0:
        good(f"excitation peaks at t = {t_pk:+.2f} fs from closest approach")
    else:
        bad(f"peak at t = {t_pk:+.2f} fs from closest approach - timing or growth problem")

    tail = amp[tf > t_pk + 1.0]
    if tail.size > 4:
        r = tail.max()/amp.max()
        if r <= 1.01: good(f"no post-peak growth (late/peak = {r:.3f})")
        else:         bad(f"field GROWS after the electron passes (late/peak = {r:.3f})")
        a, b = tail[:tail.size//2].mean(), tail[tail.size//2:].mean()
        if b <= a*1.05: good(f"late-time ring-down ({a:.2e} -> {b:.2e})")
        else:           note(f"late-time rising ({a:.2e} -> {b:.2e}) - watch this")
    else:
        note("run too short to judge post-peak behaviour; use --after 3 or more")

    early = amp[tf < -2.0]
    if early.size:
        r = early.max()/amp.max()
        if r < 1e-2:
            good(f"quiet start: before t = -2 fs the field stays at {r:.1e} x peak "
                 f"(fade-in {ramp_fs} fs)")
        else:
            bad(f"start-up transient: {r:.1e} x peak before the electron arrives; "
                "start earlier (--t-center) or fade in longer (--ramp-fs)")

    planes = sorted(f for f in glob.glob(os.path.join(outdir, "plane_*.npz"))
                    if not f.endswith("plane_coords.npz"))
    if planes:
        co = np.load(os.path.join(outdir, "plane_coords.npz"))
        x, z = co['x'], co['z']
        last = np.load(planes[-1]); E = last['E']
        t_last = float(last['t_fs']) - t_center_fs
        zz = np.abs(z)[:, None]*np.ones((1, len(x)))
        inwire = np.abs(x)[None, :] < 600
        near = (zz < 60) & inwire; far = (zz > 250) & (zz < 550) & inwire
        rr = E[near].mean()/max(E[far].mean(), 1e-30)
        if rr > 3.0: good(f"field localised on the wire (near/far = {rr:.1f}x)")
        else:        bad(f"field NOT localised (near/far = {rr:.1f}x) - filling the box")

        print("\n--- comparison with the paper's movie ---")
        if t_last > 0.8:
            sp, n = ring_spacing(E, x/1000.0, z/1000.0, x0/1000.0, t_last)
            if sp is None:
                note(f"no regular wavefronts found at t = {t_last:+.2f} fs "
                     "(reference shows rings spaced 0.104 um)")
            elif 0.08 <= sp <= 0.13:
                good(f"wavefront spacing {sp:.3f} um at t = {t_last:+.2f} fs "
                     f"({n} intervals; reference 0.104 um)")
            else:
                note(f"wavefront spacing {sp:.3f} um ({n} intervals) differs from "
                     "the reference 0.104 um")
        else:
            note("last snapshot too early for the wavefront comparison")

    wf = os.path.join(outdir, "wire_line.npz")
    if os.path.exists(wf):
        w = np.load(wf)
        tw, Ew = _trim(w['t'], w['E'])
        vf = front_speed(tw, w['x'], Ew, x0, t_center_fs*C)
        if vf is None:
            note("run too short to measure the plasmon front speed")
        elif 0.35 <= vf <= 0.65:
            good(f"plasmon front moves at {vf:.2f}c along the wire (reference ~0.5c)")
        else:
            note(f"plasmon front speed {vf:.2f}c (reference ~0.5c)")

    print()
    print("VALIDATION PASSED - safe to launch the full run" if ok
          else "VALIDATION FAILED - do not launch the long run yet")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh", nargs="?", default="paper_mesh.msh")
    ap.add_argument("--after", type=float, default=3.0,
                    help="fs to simulate after closest approach")
    ap.add_argument("--t-center", type=float, default=15.0)
    ap.add_argument("--ramp-fs", type=float, default=5.0)
    ap.add_argument("--outdir", default="validate_out")
    ap.add_argument("--clip-pct", type=float, default=0.0)
    ap.add_argument("--cfl", type=float, default=4.0)
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--fp32", action="store_true",
                    help="run solver in single precision (~10-20x faster on RTX GPUs)")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()

    if not a.check_only:
        extra = ["--clip-pct", str(a.clip_pct), "--cfl", str(a.cfl),
                 "--order", str(a.order),
                 "--t-center", str(a.t_center), "--ramp-fs", str(a.ramp_fs)]
        if a.fp32:
            extra.append("--fp32")
        run(a.mesh, a.t_center + a.after, a.outdir, extra)
    sys.exit(0 if check(a.outdir) else 1)
