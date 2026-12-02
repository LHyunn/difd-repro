#!/usr/bin/env bash
# E2 — MVTec leave-one-category-out (15 folds x lambda sweep x seeds).
#
# Per (held-out category C, lambda, seed):
#   train.py --exclude_category C      DIFD trained on the other 14 categories
#   eval_lodo.py                       separation diagnostics, held-out vs seen
#   eval_detection.py --category C     PaDiM on z_inv of the unseen category
# The "seen" detection reference for the same category is its per-category row in
# the canonical run (results/det/difd_lam*_seed*_mvtec.csv from run_all.sh).
#
# Env: same as run_all.sh (MVTEC_ROOT, NGPU / GPU_IDS, LAMBDAS, SEEDS, PY).
# A (C, lambda, seed) cell whose two result CSVs exist is skipped, so the script
# is safe to re-run after an interruption.
set -euo pipefail

: "${MVTEC_ROOT:?set MVTEC_ROOT}"
NGPU="${NGPU:-1}"
GPU_IDS="${GPU_IDS:-$(seq -s ' ' 0 $(( NGPU - 1 )))}"
read -r -a GPU_ARR <<< "$GPU_IDS"
NGPU=${#GPU_ARR[@]}
E2_CKPT_DIR="${E2_CKPT_DIR:-runs_e2}"
E2_RESULTS_DIR="${E2_RESULTS_DIR:-results_e2}"
LAMBDAS="${LAMBDAS:-0.0 0.5 1.0 2.0 5.0}"
SEEDS="${SEEDS:-42 43 44 45 46}"
CATS="${CATS:-bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper}"
PY="${PY:-python}"

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
mkdir -p "$E2_CKPT_DIR" "$E2_RESULTS_DIR/sep" "$E2_RESULTS_DIR/det"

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
echo " E2 leave-one-category-out | NGPU=$NGPU  gpus: $GPU_IDS"
echo " lambdas: $LAMBDAS | seeds: $SEEDS"
echo "=============================================================="

for cat in $CATS; do
  mkdir -p "$E2_RESULTS_DIR/det/$cat"
  for lam in $LAMBDAS; do
    for seed in $SEEDS; do
      tag="lam${lam}_seed${seed}_ho-${cat}"
      ckpt="$E2_CKPT_DIR/difd_${tag}.pt"
      sep="$E2_RESULTS_DIR/sep/${tag}.csv"
      det="$E2_RESULTS_DIR/det/$cat/difd_lam${lam}_seed${seed}_mvtec.csv"
      [ -f "$sep" ] && [ -f "$det" ] && continue
      acquire_slot
      (
        export CUDA_VISIBLE_DEVICES="$g"
        [ -f "$ckpt" ] || "$PY" train.py \
            --mvtec_root "$MVTEC_ROOT" --exclude_category "$cat" \
            --lambda_hsic "$lam" --seed "$seed" \
            --save_path "$ckpt" \
            --metrics_csv "$E2_RESULTS_DIR/disentanglement_diagnostics.csv" \
            --notes "e2_ho-${cat}"
        [ -f "$sep" ] || "$PY" eval_lodo.py \
            --ckpt "$ckpt" --mvtec_root "$MVTEC_ROOT" --out_csv "$sep"
        [ -f "$det" ] || "$PY" eval_detection.py \
            --variant difd --dataset mvtec --category "$cat" --ckpt "$ckpt" \
            --mvtec_root "$MVTEC_ROOT" \
            --lambda_hsic "$lam" --seed "$seed" \
            --out_dir "$E2_RESULTS_DIR/det/$cat"
      ) > "$E2_CKPT_DIR/${tag}.log" 2>&1 &
      SLOT_PID[$slot]=$!
    done
  done
done
wait
echo "[E2] done. See $E2_RESULTS_DIR/."
