#!/bin/bash
# Submit the v2 scaling grid: for every size N one main run (chain of CHAIN jobs),
# then one fine-tune per seed in FT_SEEDS, each starting only after the main run
# finished (--dependency=afterok). Everything is queued at once: no waiting between stages.
#
#   DRY=1 bash cluster/submit_scaling_v2.sh                 # print the plan, submit nothing
#   bash cluster/submit_scaling_v2.sh                       # 5 sizes x (main + 3 fine-tunes)
#   SIZES="1000000" FT_SEEDS="3" bash cluster/submit_scaling_v2.sh   # 1M: main copied from the laptop
#   SBATCH_ARGS="--partition=XXX --account=YYY" bash cluster/submit_scaling_v2.sh
#   MAIN_TIME=24:00:00 FT_TIME=08:00:00 ...                 # longer limits (default 12 h / 6 h)
#
# Parts that already exist are skipped (main run finished, or a fine-tune's CSV written).
set -euo pipefail
cd "$(dirname "$0")/.."

SIZES=(${SIZES:-16000 40000 100000 251000 631000})
FT_SEEDS=(${FT_SEEDS:-1 2 3})
CHAIN="${CHAIN:-2}"                 # main: 24 h jobs, the 2nd resumes if the 1st is killed
MAIN_STEPS="${MAIN_STEPS:-320333}"
MAIN_TIME="${MAIN_TIME:-12:00:00}"   # laptop 4090: 4.4 h; short requests usually start sooner
FT_TIME="${FT_TIME:-06:00:00}"       # laptop 4090: 1.6 h + averaging + evaluation
read -r -a SB <<< "${SBATCH_ARGS:-}"

source cluster/env.sh
for N in "${SIZES[@]}"; do
  [[ -f "$POOL/manifest_train_${N}.parquet" ]] || { echo "missing $POOL/manifest_train_${N}.parquet"; exit 1; }
done
[[ -f "${LAYOUT_STATS:-$POOL/layout82_stats.npz}" ]] || { echo "missing ${LAYOUT_STATS:-$POOL/layout82_stats.npz}"; exit 1; }
mkdir -p logs/slurm

submit() {   # prints the job id (or a fake one in DRY mode)
  if [[ -n "${DRY:-}" ]]; then echo "DRY_$RANDOM"; echo "sbatch $*" >&2; else sbatch --parsable "$@"; fi
}

for N in "${SIZES[@]}"; do
  final=$(printf 'logs/scaling_v2/N%s/main/checkpoints/step=%06d.ckpt' "$N" "$MAIN_STEPS")
  dep=()
  if [[ -f "$final" ]]; then
    echo "N=$N main: done ($final)"
  else
    jid=$(submit "${SB[@]}" --time "$MAIN_TIME" --job-name "v2m_N${N}" --export "ALL,N=$N,STAGE=main" cluster/train_scaling_v2.sbatch)
    chain="$jid"
    for ((k = 2; k <= CHAIN; k++)); do
      jid=$(submit "${SB[@]}" --time "$MAIN_TIME" --dependency="afterany:$jid" --job-name "v2m_N${N}" \
                   --export "ALL,N=$N,STAGE=main" cluster/train_scaling_v2.sbatch)
      chain="$chain -> $jid"
    done
    echo "N=$N main: $chain"
    dep=(--dependency="afterok:$jid")
  fi
  for S in "${FT_SEEDS[@]}"; do
    if [[ -f "results/scaling_v2/N${N}_seed${S}.csv" ]]; then echo "N=$N ft seed $S: done"; continue; fi
    fj=$(submit "${SB[@]}" ${dep[@]+"${dep[@]}"} --time "$FT_TIME" --job-name "v2f_N${N}_s${S}" \
                --export "ALL,N=$N,STAGE=ft,SEED=$S" cluster/train_scaling_v2.sbatch)
    echo "N=$N ft seed $S: $fj ${dep[*]:-}"
  done
done
