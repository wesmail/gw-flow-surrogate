#!/bin/bash
#SBATCH --job-name=fm_layout82
#SBATCH --partition=gpu4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=fm_layout82_%j.log
#SBATCH --error=fm_layout82_err_%j.log
#SBATCH --mail-user=wesmail@uni-muenster.de
#SBATCH --mail-type=END,FAIL
#
# Train the 82-token model (configs/layout82_overrides.yaml) from scratch.
# Submit from the repo root:   sbatch cluster/train_layout.sbatch
# Another seed:                SEED=43 sbatch cluster/train_layout.sbatch

# ---- paths ----
REPO="${REPO:-$SLURM_SUBMIT_DIR}"                                    # repo root (contains main.py)
DATA="${DATA:-/scratch/tmp/wesmail/ET/gw-token-study/data/n1000k}"   # 1M pool: manifest, norm_stats, shards
LOGDIR="${LOGDIR:-$REPO/logs/dev}"                                   # TensorBoard + checkpoints
STATS="$DATA/layout82_stats.npz"                                     # per-zone statistics (made below if missing)

# ---- recipe: 41 passes over the 1M training set, as for the flagship ----
# The flagship used batch 128 (320333 steps, learning rate 3e-4).  With 82 tokens the GPU has
# room for a larger batch.  STEPS = 41 * ceil(1e6 / BATCH); LR = 3e-4 * sqrt(BATCH / 128).
#   BATCH=128   STEPS=320333  LR=3.0e-4   (flagship recipe, like-for-like)
#   BATCH=512   STEPS=80114   LR=6.0e-4
#   BATCH=1024  STEPS=40057   LR=8.5e-4
BATCH="${BATCH:-512}"
STEPS="${STEPS:-80114}"
LR="${LR:-6.0e-4}"
SEED="${SEED:-42}"
NAME="${NAME:-layout82_b${BATCH}_seed${SEED}}"

# ---- environment ----
eval "$(micromamba shell hook --shell bash)"
micromamba activate pytorch
export LD_LIBRARY_PATH="$MAMBA_ROOT_PREFIX/envs/pytorch/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false COLUMNS=120 TQDM_DYNAMIC_NCOLS=0 TERM=dumb NO_COLOR=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e                                                               # stop at the first failing step
cd "$REPO"
[[ -f "$DATA/manifest.parquet" ]] || { echo "missing $DATA/manifest.parquet"; exit 1; }
[[ -f "$DATA/norm_stats.npz" ]]   || { echo "missing $DATA/norm_stats.npz"; exit 1; }
[[ -f configs/layout82_overrides.yaml ]] || { echo "not on the dev branch? configs/layout82_overrides.yaml missing"; exit 1; }
python -c "import scipy, yaml" || { echo "the environment needs scipy and pyyaml"; exit 1; }

echo "host=$(hostname)  $(date)"
echo "REPO=$REPO  branch=$(git rev-parse --abbrev-ref HEAD)  commit=$(git rev-parse --short HEAD)"
echo "DATA=$DATA"
echo "run=$NAME  batch=$BATCH  steps=$STEPS  lr=$LR  seed=$SEED"

# ---- 1. statistics per zone: once, about a minute ----
if [[ ! -f "$STATS" ]]; then
  python scripts/make_layout_stats.py --config configs/layout82_overrides.yaml \
    --manifest "$DATA/manifest.parquet" --norm-stats "$DATA/norm_stats.npz" --out "$STATS"
fi

# ---- 2. train ----
python main.py fit --config configs/n1000k_2p5m_final.yaml --config configs/layout82_overrides.yaml \
  --seed_everything "$SEED" \
  --data.manifest_path "$DATA/manifest.parquet" \
  --data.norm_stats_path "$DATA/norm_stats.npz" \
  --model.layout_stats_path "$STATS" \
  --data.batch_size "$BATCH" \
  --trainer.max_steps "$STEPS" --model.max_steps "$STEPS" --model.learning_rate "$LR" \
  --data.num_workers 4 --data.persistent_workers true --data.prefetch_factor 4 \
  --trainer.logger.init_args.save_dir "$LOGDIR" \
  --trainer.logger.init_args.name "$NAME"

echo "done $(date);  checkpoint: $LOGDIR/$NAME/version_0/checkpoints/last.ckpt"
