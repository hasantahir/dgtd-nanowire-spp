"""
run_scan.py — multi-trajectory x0 scan driver for Paper Figs. 2(h)-(i) and 3(g)-(k).

Exploits the nanowire's mirror symmetry across the yz-plane (Zhao et al.,
Sec. III.C) by sweeping x0 in [0, L/2] (default 31 trajectories, spacing 20 nm)
with snapshots disabled (--no-snaps), then calls `python -m dgtd.analysis` to
assemble the full [-L/2, L/2] EELS map, dispersion relation, |eta_r~(x0, t)|
maps (with and without azimuthal modes), return-time map, and near-field map.

Usage:
    # Run all trajectories sequentially:
    python scripts/run_scan.py paper_mesh.msh --outdir scan_out

    # Or split across a SLURM job array (e.g. --array=0-7):
    python scripts/run_scan.py paper_mesh.msh --outdir scan_out \\
        --task-id $SLURM_ARRAY_TASK_ID --num-tasks 8

    # After all trajectories finish, assemble figures:
    python -m dgtd.analysis scan_out
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import numpy as np


def _run_one(item):
    idx, total, x0, sub, cmd = item
    print(f"\n=== [{idx + 1}/{total}] x0 = {x0:.1f} nm -> {sub} ===", flush=True)
    p = subprocess.run(cmd)
    if p.returncode != 0:
        raise RuntimeError(f"trajectory x0 = {x0:.1f} nm failed (exit {p.returncode})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh", nargs="?", default="paper_mesh.msh")
    ap.add_argument("--outdir", default="scan_out")
    ap.add_argument("--x-min", type=float, default=0.0, help="start x0 in nm")
    ap.add_argument("--x-max", type=float, default=600.0, help="end x0 in nm (L/2)")
    ap.add_argument("--nx", type=int, default=31, help="number of x0 points in [x-min, x-max]")
    ap.add_argument("--total-fs", type=float, default=200.0)
    ap.add_argument("--t-center", type=float, default=15.0)
    ap.add_argument("--ramp-fs", type=float, default=5.0)
    ap.add_argument("--v", type=float, default=0.4)
    ap.add_argument("--b", type=float, default=5.0)
    ap.add_argument("--R", type=float, default=15.0)
    ap.add_argument("--L", type=float, default=1200.0)
    ap.add_argument("--cfl", type=float, default=0.35)
    ap.add_argument("--clip-pct", type=float, default=0.0)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--parallel", type=int, default=1,
                    help="concurrent trajectories (e.g. 2-3 with --fp32 on a 24 GB RTX A5000)")
    ap.add_argument("--task-id", type=int, default=0,
                    help="0-indexed worker id for array jobs")
    ap.add_argument("--num-tasks", type=int, default=1,
                    help="total number of array-job workers")
    ap.add_argument("--skip-analysis", action="store_true",
                    help="do not run dgtd.analysis automatically at the end")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    x0_grid = np.linspace(a.x_min, a.x_max, a.nx)
    my_indices = [i for i in range(len(x0_grid)) if i % a.num_tasks == a.task_id]

    print(f"Scan: {len(my_indices)}/{len(x0_grid)} trajectories assigned "
          f"(task {a.task_id}/{a.num_tasks}, parallel={a.parallel})", flush=True)

    jobs = []
    for idx in my_indices:
        x0 = float(x0_grid[idx])
        sub = os.path.join(a.outdir, f"x0_{x0:06.1f}nm")
        if os.path.exists(os.path.join(sub, "eels_line.npz")):
            print(f"  [skip] {sub} already complete", flush=True)
            continue
        cmd = [
            sys.executable, "-m", "dgtd.solver", a.mesh,
            "--outdir", sub,
            "--x0", f"{x0:.3f}",
            "--b", str(a.b),
            "--v", str(a.v),
            "--R", str(a.R),
            "--L", str(a.L),
            "--total-fs", str(a.total_fs),
            "--t-center", str(a.t_center),
            "--ramp-fs", str(a.ramp_fs),
            "--cfl", str(a.cfl),
            "--clip-pct", str(a.clip_pct),
            "--no-snaps",
        ]
        if a.fp32:
            cmd.append("--fp32")
        jobs.append((idx, len(x0_grid), x0, sub, cmd))

    if a.parallel > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=a.parallel) as ex:
            list(ex.map(_run_one, jobs))
    else:
        for job in jobs:
            _run_one(job)

    if a.num_tasks == 1 and not a.skip_analysis:
        print("\n=== Running multi-trajectory analysis (Fig. 2h-i, Fig. 3g-k) ===", flush=True)
        p = subprocess.run([sys.executable, "-m", "dgtd.analysis", a.outdir])
        sys.exit(p.returncode)


if __name__ == "__main__":
    main()
