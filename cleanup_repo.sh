#!/usr/bin/env bash
# Clean up the gw-flow-surrogate repository.
#
#   bash cleanup_repo.sh            # dry run: only prints what would happen
#   bash cleanup_repo.sh --apply    # does it
#
# Nothing is deleted. Every file is MOVED into _to_delete/<date_time>/, with its
# folder structure kept, so it can be put back with a single mv. When you are
# happy (tests pass, figures rebuild), delete _to_delete/ yourself.
#
# Never touched: data/, logs/scale_study/, last.ckpt, first_patch.pt, results that
# the paper or the figure scripts read.
set -euo pipefail
cd "$(dirname "$0")"
[[ -f main.py && -d models && -d paper_figs ]] || { echo "run this from the repository root"; exit 1; }

APPLY=0; [[ "${1:-}" == "--apply" ]] && APPLY=1
DEST="_to_delete/$(date +%Y%m%d_%H%M%S)"
N=0

move() {            # move one file or folder (if it exists) into $DEST, same relative path
  local p="${1#./}"
  [[ -e "$p" ]] || return 0
  N=$((N + 1))
  printf '  move  %s\n' "$p"
  if ((APPLY)); then mkdir -p "$DEST/$(dirname "$p")"; mv "$p" "$DEST/$p"; fi
}

backup() {          # copy a file into $DEST before it is edited
  local p="$1"
  if ((APPLY)); then mkdir -p "$DEST/$(dirname "$p")"; cp "$p" "$DEST/$p.orig"; fi
}

echo "== 1. Old code, superseded by the flow-matching pipeline (no current script imports it)"
move eval_fm_unified.py          # old evaluation; paper uses paper_figs/fig_context_fraction.py
move eval_paper.py               # old evaluation
move evalute.py                  # old evaluation (misspelled name)
move smoke_test.py               # old smoke test; tests/ covers it
move models/heads.py             # Student-t / von Mises heads of the pre-flow model
move models/losses.py            # their losses
move tests/test_losses.py        # tests of those losses
move tests/test_training.py      # imports GWSurrogateLit, which no longer exists
move tests/test_dataset_norm.py  # imports GWSurrogateLit, tests the old normalisation
move paper_figs/fig_q_anatomy.py     # old diagnostic, not in the paper
move paper_figs/fig_scaling_by_q.py  # old diagnostic, not in the paper
move scripts/create_smoke_data.py    # writes data/smoke for a config that no longer exists
move scripts/make_smoke_cf.py        # only mentioned in comments
move scripts/eda_generated_data.py   # one-off data exploration
move scripts/evaluate_model.py       # old evaluation
move scripts/generate_test5k.py      # writes data/test5k; the paper uses the test split of n1000k
move scripts/measure_floor.py        # needs evalute.py; the floor is printed by fig_context_fraction.py
move scripts/test_amp_floor.py       # one-off amplitude-floor test
move scripts/profile_generate.py     # one-off profiler run
move configs/scale_2p5m.yaml         # byte-identical copy of n1000k_2p5m_final.yaml
move archive                         # the old scale-study kit, replaced by cluster/

echo "== 2. Logs and temporary results"
move fm_reg_1M_48069134.log
move fm_reg_1M_err_48069134.log
move logs/slurm
for f in results/_slow64* results/headline_fast_check*; do move "$f"; done
move results/prefreeze                         # protocol before the freeze; results/protocol replaces it
move results/protocol/WORKLOG.md
move results/protocol/generate_test5k.log
move results/protocol/pytest_eval_protocol.log

echo "== 3. PNG figures (the paper uses the PDFs; every PNG can be rebuilt)"
while IFS= read -r -d '' f; do move "$f"; done < <(find . -name '*.png' \
  -not -path './data/*' -not -path './logs/*' -not -path './_to_delete/*' \
  -not -path './.venv/*' -not -path './.git/*' -print0 | sort -z)

echo "== 4. Parameter-estimation runs: keep config.json, posterior.csv, summary.json, result.hdf5, nessai.log"
for d in results/pe/*_snr*/; do
  [[ -d "$d" ]] || continue
  move "${d}diagnostics"
  move "${d}proposal"
  for f in "${d}"nested_sampler_resume.pkl*; do move "$f"; done
done

echo "== 5. Caches"
while IFS= read -r -d '' f; do move "$f"; done < <(find . \( -name '__pycache__' -o -name '.pytest_cache' \) \
  -not -path './_to_delete/*' -not -path './.venv/*' -prune -print0)

echo "== 6. Tidy the root"
if [[ -f train_numerics.py && ! -e scripts/train_numerics.py ]]; then
  echo "  mv    train_numerics.py -> scripts/train_numerics.py"
  ((APPLY)) && mv train_numerics.py scripts/train_numerics.py
fi

echo "== 7. Small fixes so the remaining tests pass"
if grep -q 'c \* (3 + p)' tests/test_patchify.py 2>/dev/null; then
  echo "  edit  tests/test_patchify.py  (a token has 2+P features, not 3+P)"
  if ((APPLY)); then backup tests/test_patchify.py; sed -i 's/c \* (3 + p)/c * (2 + p)/' tests/test_patchify.py; fi
fi
if grep -q 'def test_eval_fm_unified_protocol_smoke' tests/test_protocol_freeze.py 2>/dev/null; then
  echo "  edit  tests/test_protocol_freeze.py  (smoke test now runs fig_context_fraction.py, not eval_fm_unified.py)"
  if ((APPLY)); then
    backup tests/test_protocol_freeze.py
    python - <<'PY'
from pathlib import Path
p = Path("tests/test_protocol_freeze.py"); s = p.read_text()
i = s.index("def test_eval_fm_unified_protocol_smoke(")
p.write_text(s[:i] + '''def test_fig_context_fraction_protocol_smoke(smoke_env, tmp_path):
    """The frozen protocol end to end through the evaluation script used for the paper."""
    out = tmp_path / "smoke.csv"
    cmd = [
        sys.executable, str(_ROOT / "paper_figs" / "fig_context_fraction.py"), "eval",
        "--protocol", str(smoke_env["protocol"]),
        "--checkpoint", str(smoke_env["ckpt"]),
        "--norm-stats", str(smoke_env["stats"]),
        "--n-waveforms", "4",
        "--batch-size", "2",
        "--n-steps", "4",
        "--device", "cpu",
        "--out", str(out),
        "--override",
    ]
    subprocess.check_call(cmd, cwd=_ROOT)
    assert out.is_file()
    import pandas as pd
    df = pd.read_csv(out)
    required = {"mm_pt_full", "mm_strict_full", "mm_pt_window", "floor_pt_window", "dphi_peak_rad"}
    assert required.issubset(df.columns)
    side = out.with_suffix(".json")
    assert side.is_file()
    meta = json.loads(side.read_text())
    assert meta.get("protocol_sha256")
    assert meta.get("overrides")  # n_waveforms/batch/n_steps overridden
''')
PY
  fi
fi
if ! grep -qx '_to_delete/' .gitignore 2>/dev/null; then
  echo "  edit  .gitignore  (add _to_delete/, *.log, *.pkl)"
  ((APPLY)) && printf '\n# Cleanup leftovers and run logs\n_to_delete/\n*.log\n*.pkl\n*.pkl.old\n' >> .gitignore
fi

echo
echo "== Not touched, please decide yourself"
for p in train-job.sh results/fm_context_fraction_frozen.csv results/scaling logs/scale_study last.ckpt first_patch.pt; do
  [[ -e "$p" ]] && echo "  $p"
done
cat <<'TXT'
  (train-job.sh: a cluster job script, keep it only if it is the one that trained a paper model;
   fm_context_fraction_frozen*: an older evaluation, keep it only if a number in the paper comes from it;
   results/scaling: only one summary file is there, the eleven scaling CSVs live on the cluster;
   last.ckpt and first_patch.pt are the trained models: keep them, they go to Zenodo, not to git.)
TXT
echo
if ((APPLY)); then
  echo "Moved $N items into $DEST. Next: python -m pytest -q tests"
else
  echo "Dry run: $N items would be moved into _to_delete/<date_time>/. Run again with --apply."
fi
