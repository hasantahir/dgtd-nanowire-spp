#!/usr/bin/env bash
# run_dgtd.sh — run the DGTD nanowire job directly on a CUDA workstation
# (no scheduler needed).  Survives logout via nohup; logs to a timestamped file.
#
#   conda activate dgtd
#   bash run_dgtd.sh                 # foreground, short test
#   nohup bash run_dgtd.sh &         # background, full run
#
set -euo pipefail

# Simulated time from the start. Matches Zhao et al. SI Sec. S7.C (200 fs)
# and Movie_DGTD.mp4 (~-14.5 fs lead-in). Field amplitude ring-down is
# 2*hbar/gamma ~ 63 fs, so ~185 fs post-arrival cleanly resolves the 25-35 meV
# Fabry-Perot peaks without heavy tapering.
TOTAL_FS=${TOTAL_FS:-200.0}
T_CENTER=${T_CENTER:-15.0}
RAMP_FS=${RAMP_FS:-5.0}
SNAP_FS=${SNAP_FS:-0.25}
CFL=${CFL:-0.35}
CLIP_PCT=${CLIP_PCT:-0.0}
FP32=${FP32:-0}                  # set FP32=1 for ~10-20x speedup on RTX GPUs
MESH=${MESH:-paper_mesh.msh}

STAMP=$(date +%Y%m%d_%H%M%S)
OUT="out_${STAMP}"
LOG="dgtd_${STAMP}.log"
mkdir -p "$OUT"

{
  echo "host      : $(hostname)"
  echo "date      : $(date)"
  echo "conda env : ${CONDA_DEFAULT_ENV:-<none>}"
  echo "python    : $(which python)"
  nvidia-smi --query-gpu=name,memory.total,driver_version \
             --format=csv,noheader 2>/dev/null || echo "nvidia-smi not found"
  python - <<'PY'
try:
    import cupy
    print("cupy      :", cupy.__version__,
          cupy.cuda.runtime.getDeviceCount(), "device(s)")
except Exception as e:
    print("cupy      : NOT AVAILABLE ->", e, "(will fall back to NumPy/CPU)")
PY
  echo "outdir    : $OUT"
  echo "----------------------------------------"

  EXTRA_ARGS=()
  if [ "$FP32" = "1" ]; then
      EXTRA_ARGS+=(--fp32)
  fi

  python -m dgtd.solver "$MESH" \
      --total-fs "$TOTAL_FS" \
      --outdir   "$OUT" \
      --snap-fs  "$SNAP_FS" \
      --cfl      "$CFL" \
      --clip-pct "$CLIP_PCT" \
      --t-center "$T_CENTER" \
      --ramp-fs  "$RAMP_FS" \
      "${EXTRA_ARGS[@]}"

  echo "--- post-processing ---"
  python -m dgtd.postprocess "$OUT"
  echo "results in $OUT"
} 2>&1 | tee "$LOG"
