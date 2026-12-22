#!/usr/bin/env bash
# post_scan_pipeline.sh — Unattended post-scan pipeline for Zhao et al. (PRB 2026).
#
# Waits for the active multi-x0 scan (run_scan.py / dgtd.solver) to finish,
# then automatically:
#   1. Verifies all 31 scan_out trajectories exist (resumes once if any missing)
#   2. Runs multi-trajectory analysis -> Paper Fig. 2(h)-(i) & Fig. 3(g)-(k)
#   3. Generates single-trajectory plots for x0 = 0, 360, 600 nm
#   4. Runs & renders the Cap-excitation 2D movie (x0 = 600 nm, 45 fs, ~1.1 h)
#   5. Runs & renders the Center-excitation 2D movie (x0 = 0 nm, 45 fs, ~1.1 h)
#   6. Collects all final figures and movies into results_summary/ + SUMMARY.txt
#
# Usage (recommended inside a detached tmux session):
#   bash scripts/post_scan_pipeline.sh

set -uo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

PYTHON="${PYTHON:-/home/hasan/.conda/envs/dgtd/bin/python}"
LOG="$REPO_DIR/post_scan.log"
POLL_SEC=60
FAILURES=0

log() {
    printf "[%s] %s\n" "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$*" | tee -a "$LOG"
}

run_step() {
    local label="$1"
    shift
    log "START: $label"
    if "$@" >> "$LOG" 2>&1; then
        log "DONE:  $label"
    else
        local rc=$?
        log "ERROR: $label failed with exit code $rc (continuing pipeline)"
        FAILURES=$((FAILURES + 1))
    fi
}

log "======================================================================"
log "Post-scan pipeline armed in $REPO_DIR (PID $$)"
log "======================================================================"

# ------------------------------------------------------------------ Stage 0
log "Stage 0: Waiting for active run_scan.py / dgtd.solver processes to finish..."
ticks=0
while pgrep -f "python.*(run_scan\.py|dgtd\.solver)" >/dev/null 2>&1; do
    if (( ticks % 60 == 0 )); then
        n_done=$(ls -1 scan_out/x0_*/eels_line.npz 2>/dev/null | wc -l | tr -d ' ')
        log "  waiting... (${n_done}/31 trajectories complete)"
    fi
    sleep "$POLL_SEC"
    ticks=$((ticks + 1))
done
log "Active scan finished! Starting post-scan tasks..."

# ------------------------------------------------------------------ Stage 1
n_done=$(ls -1 scan_out/x0_*/eels_line.npz 2>/dev/null | wc -l | tr -d ' ')
log "Stage 1: Found ${n_done}/31 completed trajectories in scan_out/"
if (( n_done < 31 )); then
    run_step "Resume missing scan_out trajectories" \
        "$PYTHON" scripts/run_scan.py paper_mesh.msh --outdir scan_out --fp32 --parallel 1
    n_done=$(ls -1 scan_out/x0_*/eels_line.npz 2>/dev/null | wc -l | tr -d ' ')
    log "After resume: ${n_done}/31 completed trajectories"
fi

# ------------------------------------------------------------------ Stage 2
run_step "Multi-trajectory scan analysis (Fig. 2h-i, Fig. 3g-k)" \
    "$PYTHON" -m dgtd.analysis scan_out

# ------------------------------------------------------------------ Stage 3
for x0 in 0000.0 0360.0 0600.0; do
    dir="scan_out/x0_${x0}nm"
    if [[ -f "$dir/eels_line.npz" ]]; then
        run_step "Single-trajectory plots for $dir" \
            "$PYTHON" -m dgtd.postprocess "$dir" --spectrum
    else
        log "WARN: $dir/eels_line.npz not found, skipping"
    fi
done

# ------------------------------------------------------------------ Stage 4
render_movie_case() {
    local outdir="$1"
    local x0="$2"
    local mp4_name="$3"

    if [[ ! -f "$outdir/eels_line.npz" ]]; then
        run_step "2D movie simulation $outdir (x0=${x0} nm, 45 fs)" \
            "$PYTHON" -m dgtd.solver paper_mesh.msh \
            --outdir "$outdir" --x0 "$x0" --b 5.0 --v 0.4 \
            --total-fs 45.0 --t-center 15.0 --ramp-fs 5.0 \
            --snap-fs 0.25 --cfl 4.0 --clip-pct 0.0 --fp32
    else
        log "SKIP: $outdir/eels_line.npz already exists"
    fi

    run_step "Render 2D frames & plots for $outdir" \
        "$PYTHON" -m dgtd.postprocess "$outdir" --workers 0

    if compgen -G "$outdir/frames/f_*.png" >/dev/null; then
        run_step "Encode $outdir/$mp4_name" \
            ffmpeg -y -framerate 24 -pattern_type glob -i "$outdir/frames/f_*.png" \
            -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" -c:v libx264 -crf 18 -pix_fmt yuv420p \
            "$outdir/$mp4_name"
    else
        log "WARN: no frames found in $outdir/frames/"
        FAILURES=$((FAILURES + 1))
    fi
}

render_movie_case "out_cap_movie"    "600.0" "movie_cap_600nm.mp4"
render_movie_case "out_center_movie" "0.0"   "movie_center_0nm.mp4"

# ------------------------------------------------------------------ Stage 5
log "Stage 5: Assembling results_summary/"
mkdir -p results_summary

copy_if_exists() {
    local src="$1"
    local dst="$2"
    if [[ -f "$src" ]]; then
        cp -f "$src" "$dst"
    fi
}

# Multi-trajectory paper figures (Fig. 2h-i, Fig. 3g-k)
for f in fig2h_electron_field.png fig2i_nearfield.png \
         fig3g_eels_map.png fig3h_dispersion.png \
         fig3ij_eta_time.png fig3k_standing_model.png \
         scan_summary.npz; do
    copy_if_exists "scan_out/$f" "results_summary/$f"
done

# Landmark single-trajectory figures (center, off-center, cap)
for tag_dir in "center_0nm:scan_out/x0_0000.0nm" \
               "offcenter_360nm:scan_out/x0_0360.0nm" \
               "cap_600nm:scan_out/x0_0600.0nm"; do
    tag="${tag_dir%%:*}"
    dir="${tag_dir#*:}"
    copy_if_exists "$dir/eels_spectrum.png"  "results_summary/eels_spectrum_${tag}.png"
    copy_if_exists "$dir/eels_spacetime.png" "results_summary/fig2e_spacetime_${tag}.png"
    copy_if_exists "$dir/electron_field.png" "results_summary/electron_field_${tag}.png"
    copy_if_exists "$dir/wire_spacetime.png" "results_summary/fig2f_wire_${tag}.png"
done

# All 3 movies
copy_if_exists "out_20261214_232224/movie_repro.mp4"    "results_summary/movie_offcenter_360nm.mp4"
copy_if_exists "out_cap_movie/movie_cap_600nm.mp4"      "results_summary/movie_cap_600nm.mp4"
copy_if_exists "out_center_movie/movie_center_0nm.mp4"  "results_summary/movie_center_0nm.mp4"

# Write manifest
{
    echo "DGTD Silver Nanowire Replication — Completed Results Summary"
    echo "Generated: $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "Host: $(hostname)"
    echo "Scan trajectories completed: ${n_done}/31"
    echo "Pipeline errors: ${FAILURES}"
    echo ""
    echo "Files in results_summary/:"
    ls -lh results_summary/
} > results_summary/SUMMARY.txt

log "======================================================================"
log "Post-scan pipeline complete (failures=${FAILURES}). See results_summary/SUMMARY.txt"
log "======================================================================"
