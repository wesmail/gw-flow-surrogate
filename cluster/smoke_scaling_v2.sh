#!/bin/bash
# CPU smoke test of the v2 scaling jobs (about 1 minute; fine on a login node).
# Runs BOTH stages of cluster/train_scaling_v2.sbatch end to end on a tiny pool:
# main (8 steps) -> fine-tune (6 steps) -> average -> evaluate, then a resume.
# Uses this site's cluster/env.sh (so it also checks the Python environment).
# Writes only under a temporary directory; the real logs/ and results/ are untouched.
#
#   bash cluster/smoke_scaling_v2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh
TMP=$(mktemp -d "${TMPDIR:-/tmp}/gw_smoke_v2.XXXX")
trap 'rm -rf "$TMP"' EXIT
python cluster/smoke/make_tiny_pool.py "$TMP/pool"
python scripts/make_subset_manifests.py --manifest "$TMP/pool/manifest.parquet" --sizes 16 > /dev/null
python scripts/make_layout_stats.py --config cluster/smoke/tiny.yaml --manifest "$TMP/pool/manifest.parquet" \
  --norm-stats "$TMP/pool/norm_stats.npz" --n-waveforms 40 --out "$TMP/pool/layout82_stats.npz" --device cpu > /dev/null
export POOL="$TMP/pool" EXTRA_CONFIG=cluster/smoke/tiny.yaml OUTROOT="$TMP/logs" RESROOT="$TMP/results" \
       MAIN_STEPS=8 EVERY=2 FT_STEPS=6 EVAL_ROWS=4 EVAL_EXTRA="--device cpu --batch-size 4"
N=16 STAGE=main bash cluster/train_scaling_v2.sbatch > "$TMP/main.log" 2>&1 || { tail -30 "$TMP/main.log"; exit 1; }
N=16 STAGE=ft SEED=1 bash cluster/train_scaling_v2.sbatch > "$TMP/ft.log" 2>&1 || { tail -30 "$TMP/ft.log"; exit 1; }
grep -q "averaged 3 checkpoints (steps \[2, 4, 6\])" "$TMP/ft.log" || { echo "FAIL: averaging"; tail -30 "$TMP/ft.log"; exit 1; }
[[ -s "$TMP/results/N16_seed1.csv" ]] || { echo "FAIL: no evaluation CSV"; exit 1; }
# resume: pretend the main job was killed after step 4
D="$TMP/logs/N16/main/checkpoints"
rm "$D/step=000006.ckpt" "$D/step=000008.ckpt"; cp "$D/step=000004.ckpt" "$D/last.ckpt"
N=16 STAGE=main bash cluster/train_scaling_v2.sbatch > "$TMP/resume.log" 2>&1 || { tail -30 "$TMP/resume.log"; exit 1; }
grep -q "resuming from" "$TMP/resume.log" && [[ -f "$D/step=000008.ckpt" ]] || { echo "FAIL: resume"; exit 1; }
echo "smoke test OK: main, fine-tune, averaging, evaluation and resume all work here"
