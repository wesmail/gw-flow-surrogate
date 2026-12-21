#!/bin/bash
# v2 scaling study (82-token layout, full v2 recipe), ONE stage of ONE size N.
#
#   STAGE=main : main training, 320,333 steps (seed MAIN_SEED, default 42 = the laptop 1M run)
#   STAGE=ft   : self-feed fine-tune from that main run (seed SEED), 78,130 steps,
#                then average steps 62504/70317/78130 (= epochs 7-9 at 1M) and evaluate
#                rows 0-999 of the test split in fp32 with the frozen protocol.
#
# Normally submitted by cluster/submit_scaling_v2.sh (main -> 3 fine-tunes, chained).
# By hand:
#   sbatch --export=ALL,N=100000,STAGE=main        cluster/train_scaling_v2.sbatch
#   sbatch --export=ALL,N=100000,STAGE=ft,SEED=1   cluster/train_scaling_v2.sbatch
#
# Checkpoints are saved by STEP (every 7813 steps = one 1M epoch), never by epoch: at
# N=16k an epoch is only 125 steps, so "epochs 7-9" would mean something else there.
#
# Safe to submit again (or chain with --dependency=afterany):
#   * its result exists           -> exits immediately
#   * last.ckpt exists            -> resumes from it (loses < 7813 steps)
#SBATCH --job-name=gw_scale_v2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source cluster/env.sh

: "${N:?set N, e.g. --export=ALL,N=100000,STAGE=main}"
: "${STAGE:?set STAGE=main or STAGE=ft}"
MAIN_SEED="${MAIN_SEED:-42}"
MAIN_STEPS="${MAIN_STEPS:-320333}"               # = 41 x EVERY
FT_STEPS="${FT_STEPS:-78130}"                    # = 10 x EVERY
EVERY="${EVERY:-7813}"                           # one 1M epoch; checkpoint + validation interval
EVAL_ROWS="${EVAL_ROWS:-1000}"
LAYOUT_STATS="${LAYOUT_STATS:-$POOL/layout82_stats.npz}"   # the SAME file for every N (frozen)
OUTROOT="${OUTROOT:-logs/scaling_v2}"
RESROOT="${RESROOT:-results/scaling_v2}"
EXTRA_CONFIG="${EXTRA_CONFIG:-}"                 # only for smoke tests (tiny model, CPU)

CONFIGS=(-c configs/n1000k_2p5m_final.yaml -c configs/layout82_overrides.yaml -c configs/scaling_overrides.yaml)
DATA=(--data.manifest_path "$POOL/manifest_train_${N}.parquet"
      --data.norm_stats_path "$POOL/norm_stats.npz"
      --model.layout_stats_path "$LAYOUT_STATS")
ck() { printf '%s/step=%06d.ckpt' "$1" "$2"; }

MAIN_DIR="$OUTROOT/N${N}/main/checkpoints"
MAIN_FINAL="$(ck "$MAIN_DIR" "$MAIN_STEPS")"
mkdir -p logs/slurm "$RESROOT"
[[ -f "$POOL/manifest_train_${N}.parquet" ]] || { echo "missing $POOL/manifest_train_${N}.parquet"; exit 1; }
[[ -f "$LAYOUT_STATS" ]] || { echo "missing $LAYOUT_STATS (copy the laptop's data/n1000k/layout82_stats.npz)"; exit 1; }
echo "v2 scaling: N=$N stage=$STAGE  host=$(hostname)  $(date)"

if [[ "$STAGE" == main ]]; then
  if [[ ! -f "$MAIN_FINAL" ]]; then
    RESUME=()
    [[ -f "$MAIN_DIR/last.ckpt" ]] && { RESUME=(--ckpt_path "$MAIN_DIR/last.ckpt"); echo "resuming from $MAIN_DIR/last.ckpt"; }
    python main.py fit "${CONFIGS[@]}" ${EXTRA_CONFIG:+-c "$EXTRA_CONFIG"} "${DATA[@]}" \
        --seed_everything "$MAIN_SEED" \
        --trainer.max_steps "$MAIN_STEPS" --model.max_steps "$MAIN_STEPS" \
        --trainer.logger.init_args.save_dir "$OUTROOT" \
        --trainer.logger.init_args.name "N${N}" \
        --trainer.logger.init_args.version main \
        ${RESUME[@]+"${RESUME[@]}"}
  fi
  [[ -f "$MAIN_FINAL" ]] || { echo "final checkpoint $MAIN_FINAL missing after fit"; exit 1; }
  echo "done: $MAIN_FINAL   $(date)"

elif [[ "$STAGE" == ft ]]; then
  : "${SEED:?set SEED for the fine-tune, e.g. SEED=1}"
  [[ -f "$MAIN_FINAL" ]] || { echo "main run not finished: $MAIN_FINAL missing"; exit 1; }
  FT_DIR="$OUTROOT/N${N}/ft_seed${SEED}/checkpoints"
  AVG="$FT_DIR/avg_7_9.ckpt"
  CSV="$RESROOT/N${N}_seed${SEED}.csv"
  S3=$FT_STEPS; S2=$((FT_STEPS - EVERY)); S1=$((FT_STEPS - 2 * EVERY))

  # ---- 1. self-feed fine-tune (or resume) --------------------------------
  if [[ ! -f "$(ck "$FT_DIR" "$S3")" ]]; then
    if [[ -f "$FT_DIR/last.ckpt" ]]; then
      START=(--ckpt_path "$FT_DIR/last.ckpt"); echo "resuming from $FT_DIR/last.ckpt"
    else
      START=(--init_weights "$MAIN_FINAL")
    fi
    python main.py fit "${CONFIGS[@]}" -c configs/finetune_overrides.yaml ${EXTRA_CONFIG:+-c "$EXTRA_CONFIG"} \
        "${DATA[@]}" --seed_everything "$SEED" \
        --model.self_feed_prob 0.5 --model.self_feed_scale 4 \
        --trainer.max_steps "$FT_STEPS" --model.max_steps "$FT_STEPS" \
        --trainer.logger.init_args.save_dir "$OUTROOT" \
        --trainer.logger.init_args.name "N${N}" \
        --trainer.logger.init_args.version "ft_seed${SEED}" \
        "${START[@]}"
  fi

  # ---- 2. average the last three 1M-epochs -------------------------------
  if [[ ! -f "$AVG" ]]; then
    python scripts/average_checkpoints.py --out "$AVG" \
        "$(ck "$FT_DIR" "$S1")" "$(ck "$FT_DIR" "$S2")" "$(ck "$FT_DIR" "$S3")"
  fi

  # ---- 3. evaluate: frozen protocol, fp32, tuning rows 0..EVAL_ROWS-1 ---
  if [[ ! -f "$CSV" ]]; then
    python paper_figs/fig_context_fraction.py eval --checkpoint "$AVG" \
        --manifest "$POOL/manifest.parquet" --norm-stats "$POOL/norm_stats.npz" \
        --split test --n-waveforms "$EVAL_ROWS" --fractions 0 \
        --n-steps 12 --mean-of 1 --seed 1234 --amp-mode pchip ${EVAL_EXTRA:-} \
        --out "$CSV"
  fi
  echo "done: $AVG  ->  $CSV   $(date)"
else
  echo "STAGE must be main or ft, got $STAGE"; exit 1
fi
