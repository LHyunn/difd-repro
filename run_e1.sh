#!/usr/bin/env bash
# E1 — 2^4 full factorial around the canonical DIFD configuration.
#
# Factors (2 levels each):
#   H  lambda_hsic  {0.0, 2.0}   training
#   O  lambda_orth  {0.0, 0.1}   training
#   A  lambda_adv   {0.0, 0.1}   training
#   P  pool_kernel  {1, 3}       detection-time only (same checkpoint, no retraining)
# Blocks: the 5 seeds. The (O=0.1, A=0.1) corner is the canonical sweep, so those
# checkpoints are reused from run_all.sh ($CKPT_DIR) when present.
#
# Env: same as run_all.sh (MVTEC_ROOT, VISA_ROOT, NGPU / GPU_IDS, SEEDS, PY).
# Finished evals are skipped (each CSV is written once, at the end of a job),
# so the script is safe to re-run after an interruption.
set -euo pipefail

: "${MVTEC_ROOT:?set MVTEC_ROOT}"
: "${VISA_ROOT:?set VISA_ROOT}"
NGPU="${NGPU:-1}"
GPU_IDS="${GPU_IDS:-$(seq -s ' ' 0 $(( NGPU - 1 )))}"
read -r -a GPU_ARR <<< "$GPU_IDS"
NGPU=${#GPU_ARR[@]}
CKPT_DIR="${CKPT_DIR:-runs}"
E1_CKPT_DIR="${E1_CKPT_DIR:-runs_e1}"
E1_RESULTS_DIR="${E1_RESULTS_DIR:-results_e1}"
SEEDS="${SEEDS:-42 43 44 45 46}"
PY="${PY:-python}"

HSIC_LEVELS="0.0 2.0"
ORTH_LEVELS="0.0 0.1"
ADV_LEVELS="0.0 0.1"
POOL_LEVELS="1 3"

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
mkdir -p "$E1_CKPT_DIR" "$E1_RESULTS_DIR/sep" "$E1_RESULTS_DIR/det"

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
echo " E1 factorial 2^4  | NGPU=$NGPU  gpus: $GPU_IDS  seeds: $SEEDS"
echo "=============================================================="

# ---------- Phase A: train the 8 (H,O,A) cells x seed ----------
echo "[E1-A] training ..."
for h in $HSIC_LEVELS; do for o in $ORTH_LEVELS; do for a in $ADV_LEVELS; do
  for seed in $SEEDS; do
    ckpt="$E1_CKPT_DIR/difd_h${h}_o${o}_a${a}_seed${seed}.pt"
    [ -e "$ckpt" ] && { echo "  skip (exists) $ckpt"; continue; }
    canon="$CKPT_DIR/difd_lam${h}_seed${seed}.pt"
    if [ "$o" = "0.1" ] && [ "$a" = "0.1" ] && [ -f "$canon" ]; then
      ln -s "$(cd "$CKPT_DIR" && pwd)/difd_lam${h}_seed${seed}.pt" "$ckpt"
      echo "  reuse canonical $canon"
      continue
    fi
    acquire_slot
    CUDA_VISIBLE_DEVICES="$g" "$PY" train.py \
        --mvtec_root "$MVTEC_ROOT" \
        --lambda_hsic "$h" --lambda_orth "$o" --lambda_adv "$a" --seed "$seed" \
        --save_path "$ckpt" \
        --metrics_csv "$E1_RESULTS_DIR/disentanglement_diagnostics.csv" \
        --notes "e1_h${h}_o${o}_a${a}" \
        > "$E1_CKPT_DIR/train_h${h}_o${o}_a${a}_seed${seed}.log" 2>&1 &
    SLOT_PID[$slot]=$!
  done
done; done; done
wait
echo "[E1-A] done."

# ---------- Phase B: separation (MVTec in-domain + VisA transfer) ----------
echo "[E1-B] separation eval ..."
for h in $HSIC_LEVELS; do for o in $ORTH_LEVELS; do for a in $ADV_LEVELS; do
  for seed in $SEEDS; do
    ckpt="$E1_CKPT_DIR/difd_h${h}_o${o}_a${a}_seed${seed}.pt"
    out="$E1_RESULTS_DIR/sep/h${h}_o${o}_a${a}_seed${seed}.csv"
    [ -e "$ckpt" ] || { echo "  missing $ckpt"; continue; }
    [ -f "$out" ] && continue
    acquire_slot
    CUDA_VISIBLE_DEVICES="$g" "$PY" eval_separation.py \
        --ckpt "$ckpt" \
        --mvtec_root "$MVTEC_ROOT" --visa_root "$VISA_ROOT" \
        --out_csv "$out" \
        > "$E1_CKPT_DIR/sep_h${h}_o${o}_a${a}_seed${seed}.log" 2>&1 &
    SLOT_PID[$slot]=$!
  done
done; done; done
wait
echo "[E1-B] done."

# ---------- Phase C: detection, both pooling levels on every checkpoint ----------
echo "[E1-C] detection eval ..."
for h in $HSIC_LEVELS; do for o in $ORTH_LEVELS; do for a in $ADV_LEVELS; do
  for pool in $POOL_LEVELS; do
    cell="$E1_RESULTS_DIR/det/h${h}_o${o}_a${a}_p${pool}"
    mkdir -p "$cell"
    for seed in $SEEDS; do
      ckpt="$E1_CKPT_DIR/difd_h${h}_o${o}_a${a}_seed${seed}.pt"
      [ -e "$ckpt" ] || continue
      for ds in mvtec visa; do
        [ -f "$cell/difd_lam${h}_seed${seed}_${ds}.csv" ] && continue
        acquire_slot
        CUDA_VISIBLE_DEVICES="$g" "$PY" eval_detection.py \
            --variant difd --dataset "$ds" --ckpt "$ckpt" --pool_kernel "$pool" \
            --mvtec_root "$MVTEC_ROOT" --visa_root "$VISA_ROOT" \
            --lambda_hsic "$h" --seed "$seed" \
            --out_dir "$cell" \
            > "$E1_CKPT_DIR/det_h${h}_o${o}_a${a}_p${pool}_seed${seed}_${ds}.log" 2>&1 &
        SLOT_PID[$slot]=$!
      done
    done
  done
done; done; done
wait
echo "[E1-C] done. See $E1_RESULTS_DIR/."
