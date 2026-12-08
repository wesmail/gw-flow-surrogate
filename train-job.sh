#!/bin/bash
#SBATCH --job-name=fm_reg_1M
#SBATCH --partition=gpu4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=fm_reg_1M_%j.log
#SBATCH --error=fm_reg_1M_err_%j.log
#SBATCH --mail-user=wesmail@uni-muenster.de
#SBATCH --mail-type=END,FAIL

# ---- paths (EDIT for the cluster) ----
# Repo root on the cluster (directory that contains main.py / configs/).
REPO="${REPO:-$SLURM_SUBMIT_DIR}"
# 1M pool (manifest + norm_stats + waveforms_*.h5).
DATA="${DATA:-/scratch/tmp/wesmail/ET/gw-token-study/data/n1000k}"
# Checkpoint from the laptop run (end of epoch 9).
CKPT="${CKPT:-/scratch/tmp/wesmail/ET/gw-surrgate/logs/n1000k_2p5m_regression/version_1/checkpoints/last.ckpt}"
# Where TensorBoard + new checkpoints go on the cluster.
LOGDIR="${LOGDIR:-/scratch/tmp/wesmail/ET/gw-surrgate/logs}"

# ---- micromamba ----
# Adjust if your cluster hook differs:
#   export MAMBA_ROOT_PREFIX=/scratch/tmp/wesmail/micromamba_root
#   eval "$(/scratch/tmp/wesmail/micromamba/bin/micromamba shell hook -s bash -r $MAMBA_ROOT_PREFIX)"
eval "$(micromamba shell hook --shell bash)"
micromamba activate pytorch
export LD_LIBRARY_PATH="$MAMBA_ROOT_PREFIX/envs/pytorch/lib:${LD_LIBRARY_PATH:-}"

# ---- Logging hygiene for SLURM ----
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export COLUMNS=120
export TQDM_DYNAMIC_NCOLS=0
export TERM=dumb
export NO_COLOR=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"
[[ -f "$CKPT" ]] || { echo "missing CKPT=$CKPT"; exit 1; }
[[ -f "$DATA/manifest.parquet" ]] || { echo "missing DATA=$DATA/manifest.parquet"; exit 1; }
[[ -f "$DATA/norm_stats.npz" ]] || { echo "missing DATA=$DATA/norm_stats.npz"; exit 1; }

echo "host=$(hostname)  $(date)"
echo "REPO=$REPO"
echo "DATA=$DATA"
echo "CKPT=$CKPT"
echo "LOGDIR=$LOGDIR"

# Resume regression fit from laptop last.ckpt (global step ~78130 / epoch 9).
python main.py fit --config configs/n1000k_2p5m_regression.yaml \
  --data.manifest_path "$DATA/manifest.parquet" \
  --data.norm_stats_path "$DATA/norm_stats.npz" \
  --data.num_workers 4 \
  --data.persistent_workers true \
  --data.prefetch_factor 4 \
  --data.batch_size 128 \
  --trainer.logger.init_args.save_dir "$LOGDIR" \
  --ckpt_path "$CKPT"
