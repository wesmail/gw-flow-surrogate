#!/usr/bin/env bash
# Regression-head ablation with the v2 recipe (82 tokens), all steps in one go.
# Identical to the flow seed-2 model (layout82_b128 -> layout82_recipe_long) except --model.head_mode regression.
#
# Run from the repo root, in the training env (conda activate pytorch):
#   nohup bash run_regression_ablation.sh > logs/regression_ablation.log 2>&1 &
#   tail -f logs/regression_ablation.log
# Dry run (prints the commands, runs nothing):
#   DRY_RUN=1 bash run_regression_ablation.sh
set -euo pipefail

DATA=data/n1000k
FRESH=data/fresh_test_s2026
MAIN_NAME=layout82_b128_reg
FT_NAME=layout82_recipe_long_reg
D=(--data.manifest_path "$DATA/manifest.parquet" --data.norm_stats_path "$DATA/norm_stats.npz"
   --model.layout_stats_path "$DATA/layout82_stats.npz")
DRY=${DRY_RUN:-0}

stamp() { echo; echo "=== $(date '+%F %T')  $*"; }
run()   { echo "+ $*"; [ "$DRY" = 1 ] || "$@"; }
die()   { echo "ERROR: $*" >&2; exit 1; }

# newest version_N folder of a run (Lightning makes version_1 if version_0 already exists)
latest_version() {
  [ "$DRY" = 1 ] && { echo "$1/version_N"; return; }
  ls -d "$1"/version_* 2>/dev/null | sort -V | tail -1
}
check_head() {                       # the setting must have reached the run
  [ "$DRY" = 1 ] && return
  grep -q "head_mode: regression" "$1/hparams.yaml" || die "$1/hparams.yaml does not say head_mode: regression"
  echo "ok: $1/hparams.yaml has head_mode: regression"
}

# ---- before anything: right folder, right env, inputs present, no old runs in the way
[ -f main.py ] || die "run this from the repo root"
python -c "import torch, lightning; assert torch.cuda.is_available()" || die "activate the training env (pytorch) with a GPU"
for f in "$DATA/manifest.parquet" "$DATA/norm_stats.npz" "$DATA/layout82_stats.npz" "$FRESH/manifest.parquet"; do
  [ -f "$f" ] || die "missing $f"
done
for d in "logs/dev/$MAIN_NAME" "logs/finetune/$FT_NAME"; do
  [ -e "$d" ] && die "$d already exists: move it away first (or rename the runs in this script)"
done
mkdir -p results logs
T0=$(date +%s)

# ---- Step 2: main training (seed 42 from the config, as the flow run)
stamp "step 2: main training"
run python main.py fit -c configs/n1000k_2p5m_final.yaml -c configs/layout82_overrides.yaml "${D[@]}" \
  --model.head_mode regression \
  --trainer.logger.init_args.name "$MAIN_NAME"
V=$(latest_version "logs/dev/$MAIN_NAME"); check_head "$V"
MAIN="$V/checkpoints/last.ckpt"
[ "$DRY" = 1 ] || [ -f "$MAIN" ] || die "no $MAIN"

# ---- Step 3: self-feed fine-tune (seed 2, as the flow run)
stamp "step 3: self-feed fine-tune from $MAIN"
run python main.py fit -c configs/n1000k_2p5m_final.yaml -c configs/layout82_overrides.yaml \
  -c configs/finetune_overrides.yaml "${D[@]}" --init_weights "$MAIN" --seed_everything 2 \
  --model.head_mode regression \
  --model.self_feed_prob 0.5 --model.self_feed_scale 4 \
  --trainer.max_steps 78130 --model.max_steps 78130 \
  --trainer.logger.init_args.name "$FT_NAME"
V=$(latest_version "logs/finetune/$FT_NAME"); check_head "$V"
C="$V/checkpoints"

# ---- Step 4: average epochs 7-9
stamp "step 4: average epochs 7-9"
for e in 007 008 009; do [ "$DRY" = 1 ] || [ -f "$C/epoch-epoch=$e.ckpt" ] || die "no $C/epoch-epoch=$e.ckpt"; done
run python scripts/average_checkpoints.py --out "$C/avg_7_9.ckpt" \
  "$C/epoch-epoch=007.ckpt" "$C/epoch-epoch=008.ckpt" "$C/epoch-epoch=009.ckpt"

# ---- Step 5: evaluate in fp32 (old test rows, then the fresh set), Table 1 rows
for set in old fresh; do
  if [ "$set" = old ]; then MAN="$DATA/manifest.parquet"; OUT=results/headline_82_reg_avg79.csv
  else                      MAN="$FRESH/manifest.parquet"; OUT=results/headline_82_reg_avg79_fresh.csv; fi
  stamp "step 5: evaluation on the $set test set -> $OUT"
  run python paper_figs/fig_context_fraction.py eval --checkpoint "$C/avg_7_9.ckpt" \
    --manifest "$MAN" --norm-stats "$DATA/norm_stats.npz" \
    --split test --n-waveforms 5000 --fractions 0 \
    --n-steps 12 --mean-of 1 --seed 1234 --amp-mode pchip \
    --out "$OUT"
  run python scripts/headline_table.py "$OUT" --latex
done

stamp "done in $(( ($(date +%s) - T0) / 60 )) min; model: $C/avg_7_9.ckpt"
