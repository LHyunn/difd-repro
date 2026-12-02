#!/usr/bin/env bash
# End-to-end reproduction: train sweep -> separation -> detection -> aggregate -> figures.
#
# Public assets only: MVTec-AD + VisA + torch.hub DINOv2-L.
#
# Required env:
#   MVTEC_ROOT   path to MVTec-AD root (category dirs: bottle/ cable/ ...)
#   VISA_ROOT    path to VisA root     (split_csv/1cls.csv + <cat>/Data/...)
# Optional env:
#   NGPU=1       number of GPUs (jobs run NGPU-at-a-time, gpu id round-robin)
#   GPU_IDS=""   explicit GPU ids to use, e.g. "0 2 5" (default: 0..NGPU-1);
#                overrides NGPU. Jobs are pinned via per-job CUDA_VISIBLE_DEVICES.
#   RESULTS_DIR=results
#   CKPT_DIR=runs
#   LAMBDAS="0.0 0.5 1.0 2.0 5.0"
#   SEEDS="42 43 44 45 46"
#   PY=python
#
# Single-GPU serial is just NGPU=1 (the default).
#
# Usage:
#   MVTEC_ROOT=/data/mvtec VISA_ROOT=/data/visa NGPU=8 bash run_all.sh
set -euo pipefail

: "${MVTEC_ROOT:?set MVTEC_ROOT}"
: "${VISA_ROOT:?set VISA_ROOT}"
NGPU="${NGPU:-1}"
# GPU pinning uses per-job CUDA_VISIBLE_DEVICES rather than --gpu_id: selecting
# devices via torch's cuda:N proved unreliable in some container runtimes (all
# jobs landed on GPU 0). CUDA_VISIBLE_DEVICES masks at the driver level.
GPU_IDS="${GPU_IDS:-$(seq -s ' ' 0 $(( NGPU - 1 )))}"
read -r -a GPU_ARR <<< "$GPU_IDS"
NGPU=${#GPU_ARR[@]}
RESULTS_DIR="${RESULTS_DIR:-results}"
CKPT_DIR="${CKPT_DIR:-runs}"
LAMBDAS="${LAMBDAS:-0.0 0.5 1.0 2.0 5.0}"
SEEDS="${SEEDS:-42 43 44 45 46}"
PY="${PY:-python}"

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
mkdir -p "$CKPT_DIR" "$RESULTS_DIR/sep" "$RESULTS_DIR/det" figs

# A slot is one entry of GPU_ARR. A job takes the first slot whose previous job has
# exited, so a GPU never holds more jobs than it has slots (plain round-robin piled
# up to five evaluations on one GPU and ran it out of memory).
declare -a SLOT_PID
acquire_slot() {   # sets the globals $slot and $g; never call it as $(acquire_slot)
  while :; do
    for slot in "${!GPU_ARR[@]}"; do
      pid="${SLOT_PID[$slot]:-}"
      if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then g="${GPU_ARR[$slot]}"; return; fi
    done
    wait -n 2>/dev/null || sleep 2
  done
}

echo "=============================================================="
echo " DIFD reproduction  | NGPU=$NGPU"
echo " gpus   : $GPU_IDS"
echo " lambdas: $LAMBDAS"
echo " seeds  : $SEEDS"
echo "=============================================================="

# ---------- Phase A: train sweep x seed ----------
echo "[A] training sweep ..."
for lam in $LAMBDAS; do
  for seed in $SEEDS; do
    ckpt="$CKPT_DIR/difd_lam${lam}_seed${seed}.pt"
    [ -f "$ckpt" ] && { echo "  skip (exists) $ckpt"; continue; }
    acquire_slot
    CUDA_VISIBLE_DEVICES="$g" "$PY" train.py \
        --mvtec_root "$MVTEC_ROOT" \
        --lambda_hsic "$lam" --seed "$seed" \
        --save_path "$ckpt" \
        --metrics_csv "$RESULTS_DIR/disentanglement_diagnostics.csv" \
        > "$CKPT_DIR/train_lam${lam}_seed${seed}.log" 2>&1 &
    SLOT_PID[$slot]=$!
  done
done
wait
echo "[A] done."

# ---------- Phase B: separation eval (MVTec in-domain + VisA transfer) ----------
echo "[B] separation eval ..."
# The eval scripts APPEND rows (faithful to the original server code), so clear
# stale per-run CSVs first -> a re-run is idempotent (no duplicate/double-counted
# rows). Checkpoints (Phase A, the expensive part) are skipped-if-present, not cleared.
rm -f "$RESULTS_DIR"/sep/*.csv
for lam in $LAMBDAS; do
  for seed in $SEEDS; do
    ckpt="$CKPT_DIR/difd_lam${lam}_seed${seed}.pt"
    [ -f "$ckpt" ] || { echo "  missing $ckpt"; continue; }
    acquire_slot
    CUDA_VISIBLE_DEVICES="$g" "$PY" eval_separation.py \
        --ckpt "$ckpt" \
        --mvtec_root "$MVTEC_ROOT" --visa_root "$VISA_ROOT" \
        --out_csv "$RESULTS_DIR/sep/sep_lam${lam}_seed${seed}.csv" \
        > "$CKPT_DIR/sep_lam${lam}_seed${seed}.log" 2>&1 &
    SLOT_PID[$slot]=$!
  done
done
wait
echo "[B] done."

# ---------- Phase C1: detection -- DIFD z_inv PaDiM (pool=3) ----------
echo "[C1] detection (DIFD) ..."
rm -f "$RESULTS_DIR"/det/*.csv   # idempotent re-run (eval appends; covers C1 + C2)
for lam in $LAMBDAS; do
  for seed in $SEEDS; do
    ckpt="$CKPT_DIR/difd_lam${lam}_seed${seed}.pt"
    [ -f "$ckpt" ] || continue
    for ds in mvtec visa; do
      acquire_slot
      CUDA_VISIBLE_DEVICES="$g" "$PY" eval_detection.py \
          --variant difd --dataset "$ds" --ckpt "$ckpt" \
          --mvtec_root "$MVTEC_ROOT" --visa_root "$VISA_ROOT" \
          --lambda_hsic "$lam" --seed "$seed" \
          --out_dir "$RESULTS_DIR/det" \
          > "$CKPT_DIR/det_difd_lam${lam}_seed${seed}_${ds}.log" 2>&1 &
      SLOT_PID[$slot]=$!
    done
  done
done
wait
echo "[C1] done."

# ---------- Phase C2: matched-frozen baseline (pool=1 and pool=3) ----------
echo "[C2] detection (matched-frozen) ..."
for seed in $SEEDS; do
  for ds in mvtec visa; do
    for pool in 1 3; do
      acquire_slot
      CUDA_VISIBLE_DEVICES="$g" "$PY" eval_detection.py \
          --variant frozen --dataset "$ds" --pool_kernel "$pool" \
          --mvtec_root "$MVTEC_ROOT" --visa_root "$VISA_ROOT" \
          --seed "$seed" --out_dir "$RESULTS_DIR/det" \
          > "$CKPT_DIR/det_frozen${pool}_seed${seed}_${ds}.log" 2>&1 &
      SLOT_PID[$slot]=$!
    done
  done
done
wait
echo "[C2] done."

# ---------- Phase D: aggregate + figures ----------
echo "[D] aggregate + figures ..."
"$PY" aggregate.py --results_dir "$RESULTS_DIR"
"$PY" make_figures.py --results_dir "$RESULTS_DIR" --out_dir figs
echo "[D] done. See $RESULTS_DIR/ and figs/."
