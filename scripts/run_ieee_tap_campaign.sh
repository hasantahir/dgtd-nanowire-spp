#!/usr/bin/env bash
# run_ieee_tap_campaign.sh — Full unattended IEEE TAP simulation, movie,
# benchmark, and publication-figure pipeline on reznor (RTX A5000).
#
# Stages:
#   1. Oblique-incidence 2D movie + EELS sweep at x0 = 0 nm:
#        theta in {0, 15, 30, 45, 60, 70} deg, 65 fs (50 fs post-passage),
#        2D snapshots every 0.25 fs -> demonstrates Cherenkov beaming!
#   2. Doppler return-time sweep at x0 = 200 nm:
#        theta in {-45, 0, +45} deg, 30 fs -> demonstrates Doppler shift!
#   3. Parallel 32-core frame rendering + H.264 MP4 encoding for all 6 oblique
#      movies + synchronized 3-panel side-by-side comparison movie (0/45/70 deg)
#   4. Build 5 nm nanogap dimer mesh (dimer_5nm.msh) & run full GPU scaling
#      benchmark for all 4 algorithms (Batched, LTS-AB3 on wire+dimer, MP-SEM)
#   5. Generate all 3 publication-grade IEEE TAP figures (300 DPI PNG + PDF):
#        Fig A: 50 fs MP-SEM vs 50 fs FFT vs 200 fs truth + QNM pole map
#        Fig B: LTS tier scaling (wire + 5 nm dimer) & Batched GPU-DGTD scaling
#        Fig C: Oblique Cherenkov beaming ratio, spacetime, EELS, Doppler shift
#      and bundle all movies + figures into ieee_tap_results/ + SUMMARY.txt.

set -uo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

PYTHON="${PYTHON:-/home/hasan/.conda/envs/dgtd/bin/python}"
LOG="$REPO_DIR/ieee_tap_campaign.log"
OUT_OBL="$REPO_DIR/oblique_out"
OUT_RES="$REPO_DIR/ieee_tap_results"
FAILURES=0

mkdir -p "$OUT_OBL" "$OUT_RES"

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
        log "ERROR: $label failed with exit code $rc (continuing)"
        FAILURES=$((FAILURES + 1))
    fi
}

log "======================================================================"
log "IEEE TAP Unattended Campaign started in $REPO_DIR (PID $$)"
log "======================================================================"

# ------------------------------------------------------------------ Stage 1
# Oblique-incidence sweep at wire center x0 = 0 nm (pure Cherenkov beaming,
# zero geometric cap asymmetry): 65 fs total (t_center=15 fs -> 50 fs post-pass)
for th in 0 15 30 45 60 70; do
    tag=$(printf "%02d" "$th")
    dir="$OUT_OBL/center_theta_${tag}deg"
    if [[ ! -f "$dir/eels_line.npz" ]]; then
        run_step "Oblique 2D sim x0=0 nm, theta=${th} deg (65 fs)" \
            "$PYTHON" -m dgtd.solver paper_mesh.msh \
            --outdir "$dir" --x0 0.0 --b 5.0 --v 0.4 --theta-deg "$th" \
            --total-fs 65.0 --t-center 15.0 --ramp-fs 5.0 \
            --snap-fs 0.25 --cfl 4.0 --clip-pct 0.0 --fp32
    else
        log "SKIP: $dir/eels_line.npz already exists"
    fi
done

# ------------------------------------------------------------------ Stage 2
# Doppler-shifted return-time sweep at x0 = 200 nm (theta = -45, 0, +45 deg)
for th in -45 0 45; do
    if (( th < 0 )); then
        tag=$(printf "m%02d" "$((-th))")
    else
        tag=$(printf "p%02d" "$th")
    fi
    dir="$OUT_OBL/doppler_x200_theta_${tag}deg"
    if [[ ! -f "$dir/eels_line.npz" ]]; then
        run_step "Doppler sim x0=200 nm, theta=${th} deg (30 fs)" \
            "$PYTHON" -m dgtd.solver paper_mesh.msh \
            --outdir "$dir" --x0 200.0 --b 5.0 --v 0.4 --theta-deg "$th" \
            --total-fs 30.0 --t-center 15.0 --ramp-fs 5.0 \
            --no-snaps --cfl 4.0 --clip-pct 0.0 --fp32
    else
        log "SKIP: $dir/eels_line.npz already exists"
    fi
done

# ------------------------------------------------------------------ Stage 3
# Render 2D frames, spectra, wire spacetime, and H.264 movies for all 6 angles
for th in 0 15 30 45 60 70; do
    tag=$(printf "%02d" "$th")
    dir="$OUT_OBL/center_theta_${tag}deg"
    mp4="$OUT_RES/movie_oblique_theta_${tag}deg.mp4"
    if [[ -f "$dir/eels_line.npz" ]]; then
        run_step "Postprocess & render frames for theta=${th} deg" \
            "$PYTHON" -m dgtd.postprocess "$dir" --workers 0
        if compgen -G "$dir/frames/f_*.png" >/dev/null; then
            run_step "Encode $mp4" \
                ffmpeg -y -framerate 24 -pattern_type glob -i "$dir/frames/f_*.png" \
                -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" -c:v libx264 -crf 18 -pix_fmt yuv420p \
                "$mp4"
        fi
        cp -f "$dir/wire_spacetime.png" "$OUT_RES/wire_spacetime_theta_${tag}deg.png" 2>/dev/null || true
        cp -f "$dir/eels_spectrum.png"  "$OUT_RES/eels_spectrum_theta_${tag}deg.png"  2>/dev/null || true
    fi
done

# Synchronized 3-panel side-by-side comparison movie (0 vs 45 vs 70 deg)
m0="$OUT_RES/movie_oblique_theta_00deg.mp4"
m45="$OUT_RES/movie_oblique_theta_45deg.mp4"
m70="$OUT_RES/movie_oblique_theta_70deg.mp4"
if [[ -f "$m0" && -f "$m45" && -f "$m70" ]]; then
    run_step "Encode 3-panel Cherenkov comparison movie (0 / 45 / 70 deg)" \
        ffmpeg -y -i "$m0" -i "$m45" -i "$m70" \
        -filter_complex "[0:v]scale=640:-2[v0];[1:v]scale=640:-2[v1];[2:v]scale=640:-2[v2];[v0][v1][v2]hstack=inputs=3,pad=ceil(iw/2)*2:ceil(ih/2)*2" \
        -c:v libx264 -crf 18 -pix_fmt yuv420p \
        "$OUT_RES/movie_cherenkov_comparison_0_45_70deg.mp4"
fi

# ------------------------------------------------------------------ Stage 4
# Build 5 nm nanogap dimer mesh + run full GPU scaling benchmark of all algorithms
if [[ ! -f "$REPO_DIR/dimer_5nm.msh" ]]; then
    run_step "Generate curved Tet10 5 nm nanogap dimer mesh (dimer_5nm.msh)" \
        "$PYTHON" scripts/make_dimer_mesh.py dimer_5nm.msh --gap 5.0
else
    log "SKIP: dimer_5nm.msh already exists"
fi

run_step "Full RTX A5000 benchmark (Batched + LTS on wire & 5nm dimer + MP-SEM)" \
    env PYTHONUNBUFFERED=1 "$PYTHON" scripts/bench_ieee_tap.py paper_mesh.msh \
    --dimer-mesh dimer_5nm.msh --fp32 --steps 25 \
    --batches 1 2 4 8 --lts-tiers 1 2 3 4 --dimer-tiers 1 2 3 4 5 \
    --scan-dir scan_out --json-out "$OUT_RES/bench_results.json"

# ------------------------------------------------------------------ Stage 5
# Generate all 3 publication-grade IEEE TAP comparison figures (PNG + PDF)
run_step "Generate IEEE TAP publication figures A, B, C (300 DPI PNG + PDF)" \
    "$PYTHON" scripts/plot_ieee_tap_figures.py \
    --outdir "$OUT_RES" \
    --scan-dir scan_out \
    --oblique-dir "$OUT_OBL" \
    --bench-json "$OUT_RES/bench_results.json"

# Manifest
{
    echo "IEEE TAP Campaign — Completed Results Summary"
    echo "Generated: $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "Host: $(hostname)"
    echo "Pipeline errors: ${FAILURES}"
    echo ""
    echo "Files in ieee_tap_results/:"
    ls -lh "$OUT_RES/"
} > "$OUT_RES/SUMMARY.txt"

log "======================================================================"
log "IEEE TAP Campaign complete (failures=${FAILURES}). See ieee_tap_results/SUMMARY.txt"
log "======================================================================"
