# gw-flow-surrogate

Autoregressive flow-matching surrogate for **NRHybSur3dq8** (2,2)-mode aligned-spin
binary black hole waveforms.

Two models live in this repository:

| | **v2: 82-token model** (branch `dev`) | **v1: paper flagship** (tag `paper-v1`) |
|---|---|---|
| Tokens per waveform | 82, of three lengths (coarse inspiral, fine merger) | 320, all 32 samples long |
| Training | flagship recipe + self-feed fine-tune + weight averaging | flagship recipe |
| Free-running mismatch, 4000 held-out waveforms: median | **5.0 × 10⁻⁵** | 3.25 × 10⁻⁴ |
| p90 / p99 | 2.4 × 10⁻⁴ / 5.7 × 10⁻⁴ | 7.35 × 10⁻⁴ / 1.36 × 10⁻³ |
| Waveforms above 10⁻³ | 8 of 4000 (0.2 %) | 136 of 4000 (3.4 %) |
| Representation floor (true tokens) | 3.0 × 10⁻⁶ | 4.5 × 10⁻⁵ |
| Network time per waveform, batch 1024, RTX 4090 Laptop | about 1 ms (see [§8](#8-speed)) | 6.0 ms |

Status of v2 (December 2026): **one** trained model. A repeat with another seed is
pending, and so are its first-patch network, the Euler-step scan, the error map,
parameter estimation and the scaling study. The submitted paper describes **v1**.

## Table of contents

1. [What this is](#1-what-this-is)
2. [Installation](#2-installation)
3. [Data generation](#3-data-generation)
4. [Training the v2 model (82 tokens)](#4-training-the-v2-model-82-tokens)
5. [Training the v1 flagship (320 tokens)](#5-training-the-v1-flagship-320-tokens)
6. [Evaluation](#6-evaluation)
7. [Scaling study](#7-scaling-study)
8. [Speed](#8-speed)
9. [Parameter estimation with ET (2L)](#9-parameter-estimation-with-et-2l)
10. [Diagnostic scripts](#10-diagnostic-scripts)
11. [Repository layout](#11-repository-layout)
12. [Known limitations and lessons](#12-known-limitations-and-lessons)
13. [Citation / acknowledgements](#13-citation--acknowledgements)

---

## 1. What this is

The surrogate models the (2,2) mode of quasi-circular, spin-aligned binary black
hole waveforms from NRHybSur3dq8. The parameters are $\theta = (q,\chi_{1z},\chi_{2z})$
in the box $q\in[1,8]$, $|\chi_{iz}|\le 0.8$.

Each waveform on a fixed grid ($t/M \in [-5000,\,130]$, $\mathrm{d}t = 0.5\,M$)
is written as log-amplitude and phase, cut into patches, and every patch becomes
one token of 34 numbers: the mean log-amplitude, the phase advance over the patch,
and 32 phase values relative to a straight line. A decoder-only transformer
(about 3.1 M parameters) reads the tokens so far and $\theta$, and a
**flow-matching head** draws the next token (12 Euler steps). Generation starts
from the first token and produces the rest one after another.

**v1** cuts the waveform into 320 equal patches of 32 samples (16 M).

**v2** uses patches of different length (`models/patch_layout.py`):

| Zone | Time from peak | Patches | Patch length |
|---|---|---|---|
| Inspiral | −5000 M to −520 M | 35 | 256 samples (128 M) |
| Late inspiral | −520 M to −56 M | 29 | 32 samples |
| Merger | −56 M to +48 M | 13 | 16 samples |
| Ringdown | +48 M to +128 M | 5 | 32 samples |

Every token still holds 32 phase values, so the network is unchanged. A coarse
patch stores them at a wider spacing and the decoder interpolates with a cubic
spline. This cuts the steps per waveform from 320 to 82, and the finer merger
patches lower the error of the representation itself from 4.5 × 10⁻⁵ to
3.0 × 10⁻⁶.

---

## 2. Installation

Two environments are used.

| Env | Role |
|-----|------|
| `pytorch` | Training, evaluation, paper figures (CUDA PyTorch + Lightning, SciPy, PyYAML). |
| `igwn-py311` | Data generation and PE: `gwsurrogate`, LALSuite, bilby, nessai. For GPU PE this env also needs a CUDA-capable PyTorch. |

From the repo root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# plus a CUDA build of torch matching your driver

python -c "import torch; print(torch.cuda.is_available())"
pytest -q tests
```

**External data (not in git)**

- **NRHybSur3dq8 (gwsurrogate).** Downloaded once with
  `python scripts/gen_shard.py download`. Loading the surrogate does not
  re-download if the `.h5` file is present.
- **LAL waveform data** (for wrapper check A against bilby's LAL `NRHybSur3dq8`).
  Zenodo record [14999310](https://zenodo.org/records/14999310), file
  `NRHybSur3dq8_lal_v1.0.h5` (MD5 `5ffba6443e3508f0f79f70b5d64eaf60`). Keep it
  outside the repo and `export LAL_DATA_PATH=/path/to/lal_data_dir`.
- **ET noise curves.** Official CoBA HFLF-cryo ASDs; download commands and
  SHA-256 sums are in [`asd/README.md`](asd/README.md).

---

## 3. Data generation

Waveforms come from NRHybSur3dq8 on the grid above, modes `(2,2)`. Train and
validation use a scrambled Sobol sequence in the box; test is uniform in the box;
OOD is outside it. Outputs are HDF5 shards plus a Parquet manifest.

The pool `data/n1000k/` has **1 000 000** train, **100 000** validation,
**5000** test and **500** OOD waveforms in **64** shards (about 180 GB), seed **42**.

### Laptop (one process)

```bash
python scripts/gen_shard.py download
python -m data_generation.cli generate \
  --output-dir data/n1000k \
  --n-train 1000000 --n-test 5000 --n-ood 500 \
  --n-files 64 --val-fraction 0.1 --seed 42
```

This takes many CPU-days for the full pool; use the cluster path for production.

### Cluster

Edit `cluster/env.sh` and the `#SBATCH --partition` / `--account` lines, and put a
reference manifest and the frozen `norm_stats.npz` under `data/ref/`:

```bash
python scripts/gen_shard.py plan \
  --infer-from data/ref/n1000k_manifest.parquet \
  --reference  data/ref/n1000k_manifest.parquet      # expect: PLAN MATCHES THE REFERENCE
sbatch --array=0-63 cluster/gen_pool.sbatch          # re-submitting skips finished shards
bash cluster/finalize_pool.sh
```

`finalize_pool.sh` combines the shard manifests, compares them with the reference,
copies the frozen `norm_stats.npz` into the pool (it never recomputes it) and
builds the nested training manifests.

### Normalisation

- **v1:** one set of patch statistics, `data/n1000k/norm_stats.npz` (keys
  `log_a_mean/std`, `delta_phi_mean/std`), frozen once and reused for every run.
  The phase-residual scale is the config value `model.residual_scale: 0.08152`.
- **v2:** each zone has its own statistics, because a 256-sample patch advances
  the phase about eight times as far as a 32-sample one. They are computed once by
  `scripts/make_layout_stats.py` (section 4) and stored **inside every checkpoint**,
  so evaluating a v2 checkpoint needs no extra file. The dataset still opens
  `norm_stats.npz`, so both files are passed.

---

## 4. Training the v2 model (82 tokens)

Times are for an RTX 4090 Laptop GPU. `$DATA` is the pool directory.

```bash
DATA=data/n1000k
D="--data.manifest_path $DATA/manifest.parquet --data.norm_stats_path $DATA/norm_stats.npz \
   --model.layout_stats_path $DATA/layout82_stats.npz"
```

**Step 1: statistics per zone** (about a minute, once):

```bash
python scripts/make_layout_stats.py --config configs/layout82_overrides.yaml \
  --manifest $DATA/manifest.parquet --norm-stats $DATA/norm_stats.npz --out $DATA/layout82_stats.npz
```

**Step 2: main training** with the v1 recipe unchanged (batch 128, 320 333 steps =
41 epochs, cosine learning rate 3 × 10⁻⁴ → 3 × 10⁻⁵; about 4.4 h at 20 steps/s):

```bash
python main.py fit -c configs/n1000k_2p5m_final.yaml -c configs/layout82_overrides.yaml $D \
  --trainer.logger.init_args.name layout82_b128
```

The last checkpoint of this step is **not** usable on its own (free-running
mismatch about 5 × 10⁻²; see [§12](#12-known-limitations-and-lessons)).

**Step 3: self-feed fine-tune**, 10 epochs, learning rate 3 × 10⁻⁵ → 3 × 10⁻⁶
(about 1.6 h):

```bash
MAIN=logs/dev/layout82_b128/version_0/checkpoints/last.ckpt
python main.py fit -c configs/n1000k_2p5m_final.yaml -c configs/layout82_overrides.yaml \
  -c configs/finetune_overrides.yaml $D --init_weights $MAIN --seed_everything 2 \
  --model.self_feed_prob 0.5 --model.self_feed_scale 4 \
  --trainer.max_steps 78130 --model.max_steps 78130 \
  --trainer.logger.init_args.name layout82_recipe_long
```

- `--init_weights` takes the weights only; optimizer, schedule and all settings
  come from the configs and the command line. (`--ckpt_path` would resume the old
  run instead.)
- **Self-feed:** half of the history tokens are replaced by the model's own
  one-step predictions, with their error stretched 4 times (`self_feed_scale`) to
  the size the model meets when it generates on its own. The targets stay the true
  tokens. The model learns to correct a wrong history instead of building on it.

**Step 4: average the last three epochs** (seconds):

```bash
C=logs/finetune/layout82_recipe_long/version_0/checkpoints
python scripts/average_checkpoints.py --out $C/avg_7_9.ckpt \
  "$C/epoch-epoch=007.ckpt" "$C/epoch-epoch=008.ckpt" "$C/epoch-epoch=009.ckpt"
```

Each epoch leaves a small systematic bias in the phase advance, with a different
sign from epoch to epoch; the average cancels most of it. Averaging only works for
close epochs at low learning rate: epochs 5 to 9 gave 2.8 × 10⁻⁴ instead of
1.4 × 10⁻⁴ (training precision, tuning rows).

**Step 5: evaluate in full precision** ([§6.2](#62-error-budget-both-models)).
The averaged v2 model is better in fp32 than in the bf16 it was trained in
(held-out median 5.0 × 10⁻⁵ against 1.4 × 10⁻⁴).

---

## 5. Training the v1 flagship (320 tokens)

`configs/n1000k_2p5m_final.yaml`: about 3.1 M parameters (paper label "2.5 M"),
batch 128, bf16-mixed, cosine learning rate with 500 warm-up steps,
`dphi_weight=30`, `la_weight=10`, `residual_scale=0.08152`,
`max_steps = 320333 = 41 × 7813`.

```bash
python main.py fit --config configs/n1000k_2p5m_final.yaml
export FT=path/to/last.ckpt          # the end-of-schedule checkpoint (step 320333)
```

The paper uses the end-of-schedule checkpoint, not early stopping by
`val_mismatch`.

`configs/n1000k_2p5m_regression.yaml` trains the same network with a deterministic
regression head (the head ablation in the paper).

---

## 6. Evaluation

The test split has 5000 waveforms. Rows **0–999** are for tuning; rows
**1000–4999** are held out and give the reported numbers. The mismatch is the
white-noise mismatch over the full waveform, optimised over time and phase.

### 6.1 Frozen protocol and Table 1 (both models)

Canonical file: [`results/protocol/PROTOCOL.yaml`](results/protocol/PROTOCOL.yaml).

| Knob | Value |
|------|-------|
| Generation | $\theta$-only, true first patch as start token |
| Flow steps | 12 Euler steps, `mean_of=1`, `temperature=1`, seed `1234` |
| Amplitude | PCHIP |
| Checkpoint | final step of the 320 333-step schedule |

```bash
python paper_figs/fig_context_fraction.py eval --checkpoint "$FT" \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --split test --n-waveforms 5000 --fractions 0 \
  --n-steps 12 --mean-of 1 --seed 1234 --amp-mode pchip \
  --out results/headline_K12_M1.csv
python scripts/headline_table.py results/headline_K12_M1.csv --latex    # Table 1
```

The v2 model uses the same command; the scripts read the token layout from the
checkpoint (5–10 min each on the laptop, estimate):

```bash
C=logs/finetune/layout82_recipe_long/version_0/checkpoints
python paper_figs/fig_context_fraction.py eval --checkpoint $C/avg_7_9.ckpt \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --split test --n-waveforms 5000 --fractions 0 \
  --n-steps 12 --mean-of 1 --seed 1234 --amp-mode pchip \
  --out results/headline_82_avg79.csv
python scripts/headline_table.py results/headline_82_avg79.csv --latex   # Table 1
python paper_figs/fig_dephasing.py --checkpoint $C/avg_7_9.ckpt \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --eval-csv results/headline_82_avg79.csv --out fm_dephasing_82          # Figure 4
```

- `headline_table.py` prints the four rows of Table 1 (held out, tuning,
  χ_eff > 0.4, gauge-fixed) with 95 % bootstrap intervals. Check it on the v1
  CSV first: held out 3.25 × 10⁻⁴ [3.16, 3.33], 96.6 % [96.0, 97.2].
- The v2 waveform covers 10 256 samples, the v1 waveform 10 240 (8 M more
  ringdown for v2).
- The v2 median should be close to the 5.03 × 10⁻⁵ of §6.2. That number comes
  from `eval_teacher_forced.py`, a different script with the same generation,
  settings and full-length mismatch; a small difference from GPU
  non-determinism is possible.

### 6.2 Error budget (both models)

`scripts/eval_teacher_forced.py` builds each waveform in several ways and compares
each with the reference:

| Row | How each token is obtained | What it measures |
|---|---|---|
| true tokens (floor) | nothing predicted | error of the representation |
| teacher-forced | predicted from the **true** history | per-token error, without feedback |
| only phase advance / log-amplitude / in-patch shape | one part predicted, rest true | which part carries the error |
| free-running | predicted from the model's **own** history | what you get in use |

A second table splits the phase error by time zone (the v2 zones; v1 checkpoints
are binned at the same times). The layout is read from the checkpoint.

```bash
C=logs/finetune/layout82_recipe_long/version_0/checkpoints
EVH="--manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
     --first-row 1000 --n-waveforms 4000 --n-steps 12"

python scripts/eval_teacher_forced.py --checkpoint $C/avg_7_9.ckpt $EVH \
  --out results/tf_82_avg79_fp32_heldout.csv                     # full precision
python scripts/train_numerics.py scripts/eval_teacher_forced.py \
  --checkpoint $C/avg_7_9.ckpt $EVH --out results/tf_82_avg79_heldout.csv   # bf16, as in training
```

Measured on the 4000 held-out waveforms (free-running):

| | Median | p90 | p99 | Below 10⁻³ | Phase error at peak |
|---|---|---|---|---|---|
| v2, fp32 | 5.03 × 10⁻⁵ | 2.39 × 10⁻⁴ | 5.74 × 10⁻⁴ | 99.8 % | 0.024 rad |
| v2, bf16 | 1.43 × 10⁻⁴ | 5.45 × 10⁻⁴ | 1.43 × 10⁻³ | 97.8 % | 0.055 rad |
| v1, frozen protocol | 3.25 × 10⁻⁴ | 7.35 × 10⁻⁴ | 1.36 × 10⁻³ | 96.6 % | |

A second sampler seed (`--seed 4321`) gave the same v2 numbers on the tuning rows
(median 4.98 × 10⁻⁵ against 4.84 × 10⁻⁵). The v2 window covers 10 256 samples,
the v1 window 10 240 (8 M more ringdown for v2).

### 6.3 Error map (UQ)

`scripts/error_map_calibration.py` predicts each waveform's mismatch from $\theta$
(k-nearest neighbours on calibration rows) and adds a split-conformal bound that
holds with probability ≥ 90 % for new $\theta$. Input is any per-waveform
evaluation CSV; no GPU, seconds.

```bash
python scripts/error_map_calibration.py --csv results/headline_K12_M1.csv \
  --n-cal 1000 --out results/error_map.csv
```

So far it has been calibrated for v1 only.

### 6.4 Paper figure scripts (both models)

| Script | Figure | Command |
|--------|--------|---------|
| `fig_context_fraction.py` | accuracy against the length of the true start | `eval` / `plot`, see 6.1 |
| `fig_param_map.py` | error map in $(q,\chi_{\mathrm{eff}})$ | `python paper_figs/fig_param_map.py results/headline_K12_M1.csv --rows headline --out fm_param_map` |
| `fig_waveform.py` | true against model waveforms | `python paper_figs/fig_waveform.py --checkpoint "$FT" --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz --eval-csv results/headline_K12_M1.csv --out fm_waveform` |
| `fig_dephasing.py` | phase and amplitude error against time | as `fig_waveform.py`, `--out fm_dephasing` |
| `fig_calibration.py` | does the sample spread predict the error? | `eval ... --S 8 --n-waveforms 1000 --out results/calibration_K12.csv`, then `plot` |
| `fig_scaling_final.py` | data-scaling law | `python paper_figs/fig_scaling_final.py --summary results/paper/scaling_summary.csv` |
| `fig_speed_frontier.py` | timing and speed–accuracy frontier | see [§8](#8-speed) |
| `fig_pe.py` | PE corner plots, bias against SNR, PE table | `python paper_figs/fig_pe.py --results results/pe --out fm_pe` |

Every script that regenerates waveforms (`fig_context_fraction`, `fig_waveform`,
`fig_dephasing`, `fig_calibration`, `fig_speed_frontier`) reads the token layout
from the checkpoint, so the same commands work for v2 (replace `"$FT"` and the
CSV name). Figures go to `paper_figs/out/`.

---

## 7. Scaling study

**v1 (in the paper):** one pool; nested Sobol prefixes
$N \in \{16\mathrm{k},\,40\mathrm{k},\,100\mathrm{k},\,251\mathrm{k},\,631\mathrm{k},\,1\mathrm{M}\}$;
the same validation and test sets, the same frozen normalisation and the same
320 333 steps for every run.

```bash
python scripts/make_subset_manifests.py --manifest data/n1000k/manifest.parquet \
  --sizes 16000 40000 100000 251000 631000 1000000
DRY=1 bash cluster/submit_scaling.sh            # print the plan
bash cluster/submit_scaling.sh                  # all sizes, seed 0
SEEDS="1 2" bash cluster/submit_scaling.sh      # more seeds
python scripts/make_scaling_summary.py --glob 'results/scaling/N*_seed*.csv' \
  --out results/paper/scaling_summary.csv
```

`configs/scaling_overrides.yaml` sets validation and checkpoints every 7813 steps,
so the last file is exactly the end of the schedule. Each job evaluates rows 0–999
with the frozen protocol.

**v2 (full recipe of §4 at every size).** Same sizes and the same frozen
statistics (`norm_stats.npz` and `layout82_stats.npz` of the full pool) for every
N. Per size: one main run (seed 42, as the laptop 1M run), then three self-feed
fine-tunes from it (seeds 1, 2, 3), each averaged and evaluated on rows 0–999.
The seed spread of v2 comes from the fine-tune (two fine-tunes of one main run
differ 3.4×), so three fine-tune seeds measure the known noise; the main-run noise
is not measured.

Checkpoints are saved by step (every 7813 steps = one 1M epoch), never by epoch:
at N = 16k an epoch is 125 steps. "Epochs 7–9" of the 1M fine-tune are steps
62 504, 70 317 and 78 130, and those are averaged at every N.

```bash
# on the cluster, once: the layout statistics of the full pool (copy of the laptop file)
sha256sum "$POOL/layout82_stats.npz"            # must equal the laptop's data/n1000k/layout82_stats.npz
bash cluster/smoke_scaling_v2.sh                # CPU, about 1 minute: both stages + resume
DRY=1 SBATCH_ARGS="--partition=..." bash cluster/submit_scaling_v2.sh     # print the plan
SBATCH_ARGS="--partition=..." bash cluster/submit_scaling_v2.sh           # 5 sizes x (main + 3 fine-tunes)
# 1M: copy the laptop main run to logs/scaling_v2/N1000000/main/checkpoints/step=320333.ckpt, then
SIZES=1000000 FT_SEEDS=3 SBATCH_ARGS="--partition=..." bash cluster/submit_scaling_v2.sh
python scripts/make_scaling_summary.py --glob 'results/scaling_v2/N*_seed*.csv' \
  --out results/paper/scaling_summary_v2.csv
```

The fine-tunes wait for their main run (`--dependency=afterok`), so the whole grid
is queued at once. Jobs are safe to resubmit: finished parts are skipped and a
killed run resumes from `last.ckpt`. Keep `num_workers: 0`: the shard plan and the
prefetch thread live in the main process (each worker would decode the same shard).
Cost: about 4.4 GPU hours per main run and 1.6 h per fine-tune
(laptop 4090 numbers).

---

## 8. Speed

Measured with `pe/time_fm.py` on an RTX 4090 Laptop GPU, warm calls, CUDA graphs
(`GW_FAST_ROUTE=cudagraph`), milliseconds per waveform:

| Batch | v1, learned first patch | v2, total | v2, of which NRHybSur3dq8 (first token) |
|---|---|---|---|
| 1 | 190 | 108 | small |
| 1024 | 6.0 | 6.5 | 5.5 |

v2 needs 82 sequential steps instead of 320. Its network alone takes about 1 ms
per waveform at batch 1024 (±10 %, from timings rounded to 0.1 s); today the total
is dominated by NRHybSur3dq8, which still supplies the first token. A first-patch
network for v2, as v1 has, is the next step. For comparison, NRHybSur3dq8 needs
6.0 ms per waveform on one CPU core and 1.5 ms on 32 cores. The v2 timing was
measured with a model of the same architecture before weight averaging, which does
not change the speed.

```bash
GW_FAST_ROUTE=cudagraph python pe/time_fm.py --checkpoint <checkpoint> \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --batches 1 64 1024 [--first-patch first_patch.pt]       # v1 or v2 network (must match the model)
```

The first call of each batch size compiles (1 to 2.5 minutes) and prints many
`AUTOTUNE` and `out of resource` lines; these are harmless.

v1 first-patch network:

```bash
python scripts/first_patch_tool.py fit --checkpoint "$FT" \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --n-train 20000 --out first_patch.pt
python scripts/first_patch_tool.py eval --checkpoint "$FT" --first-patch first_patch.pt \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --n-waveforms 1000 --n-steps 12 --out results/first_patch_eval.csv
```

v2 first-patch network: the same tool; it reads the layout from the checkpoint.
The v2 first token is one 256-sample patch (128 M, from −5000 M), normalised with
the first zone's statistics. The network stores the layout and those statistics
and is refused by a model with another token format. It depends only on the data
and the layout statistics, not on the model weights, so one network serves both
v2 seeds (they share the statistics file).

```bash
M=models_release/layout82_v1.ckpt
# 1. fit (minutes): first tokens of 20 000 training waveforms
python scripts/first_patch_tool.py fit --checkpoint $M \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --n-train 20000 --out models_release/first_patch_82.pt
# 2. decision test on the tuning rows: true vs learned first token, same noise
python scripts/first_patch_tool.py eval --checkpoint $M --first-patch models_release/first_patch_82.pt \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --n-waveforms 1000 --n-steps 12 --out results/first_patch_82_eval.csv
# 3. standalone Table 1 on the fresh set (if 2 passes)
python paper_figs/fig_context_fraction.py eval --checkpoint $M --first-patch models_release/first_patch_82.pt \
  --manifest data/fresh_test_s2026/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --split test --n-waveforms 5000 --fractions 0 \
  --n-steps 12 --mean-of 1 --seed 1234 --amp-mode pchip \
  --out results/headline_82_fresh_learned.csv
python scripts/headline_table.py results/headline_82_fresh_learned.csv --latex
```

The "true" column of step 2 is the headline evaluation itself: on rows 0–999 it
reproduces `mm_pt_full` of `results/headline_82_avg79.csv` (same seed rule, same
batches of 64). Check that first.

The full speed–accuracy frontier (v1):

```bash
python paper_figs/fig_speed_frontier.py time --checkpoint "$FT" \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --steps 6 8 10 12 15 20 40 80 --batch-sizes 1 16 64 256 1024 --out results/speed_model.csv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python paper_figs/fig_speed_frontier.py ref --manifest data/n1000k/manifest.parquet \
  --n 50 --out results/speed_nrhybsur.json
python paper_figs/fig_speed_frontier.py plot results/speed_model.csv \
  --ref results/speed_nrhybsur.json --acc-glob "results/sampler*/K*_M1.csv" --frozen-steps 12
```

---

## 9. Parameter estimation with ET (2L)

Use the `igwn-py311` env (gwsurrogate + bilby + nessai + CUDA torch). The
wrapper `pe/fm_waveform.py` accepts v1 and v2 checkpoints; the first token comes
from NRHybSur3dq8, or from the model's own first-patch network with `--first-patch`
(v1 or v2, §8). Every waveform uses
the same fixed noise draw, so the model is a deterministic function of $\theta$.
The PE results in the paper are for v1.

**Design.** Zero-noise injection of NRHybSur3dq8 (detector frame
$m_1=200\,M_\odot$, $m_2=100\,M_\odot$, $\chi=0.3/-0.2$) through the same wrapper
as the recovery. Network: ET 2L (Sardinia + Meuse-Rhine, 15 km arms, 45°),
CoBA HFLF-cryo ASD; detectors in `pe/et_detectors.py`. Sky fixed; orbital phase
marginalised. Eight sampled parameters: chirp mass, mass ratio, $\chi_1$, $\chi_2$,
luminosity distance, $\theta_{jn}$, $\psi$, geocent time. Sampler nessai with a
vectorised GPU likelihood. Grid: SNR $\in\{15,30,60,120\}$ × {reference, model}.

```bash
export LAL_DATA_PATH=/path/to/lal_data_dir
export FT=path/to/checkpoint

# 1. wrapper checks (A: wrapper vs LAL, B: model vs reference, C: batch independence, D: timing)
python pe/check_wrapper.py --checkpoint "$FT" \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --asd asd/ET_HFLF_cryo_15km.txt --out results/pe_check.json

# 2. smoke test (ln L at the truth, ms per likelihood)
python pe/run_pe.py --model fm --snr 30 --test --checkpoint "$FT" \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --asd asd/ET_HFLF_cryo_15km.txt            # add --first-patch <network of this model> (v1 or v2)

# 3. all eight runs (ONLY=fm / ONLY=nr, SNRS="30 60", OUT=results/pe)
bash pe/run_all_pe.sh

# 4. figures and table
python paper_figs/fig_pe.py --results results/pe --out fm_pe
```

Each run writes `posterior.csv`, `summary.json` and the nessai state to
`results/pe/<model>_snr<snr>/`; nessai resumes if interrupted.

---

## 10. Diagnostic scripts

| Script | What it does |
|---|---|
| `scripts/eval_teacher_forced.py` | error budget and phase error per time zone (§6.2) |
| `scripts/measure_floor.py` | error of the representation for any patch layout, no model; split into amplitude and phase |
| `scripts/make_layout_stats.py` | per-zone normalisation for a v2 layout |
| `scripts/average_checkpoints.py` | averages the weights of several epochs of one run |
| `scripts/train_numerics.py` | runs any script under bf16 autocast, as in training: `python scripts/train_numerics.py <script> <args>` |
| `scripts/headline_table.py` | Table 1 from an evaluation CSV, with bootstrap intervals (§6.1) |
| `scripts/measure_dphi_bias.py` | systematic against random part of the per-patch phase-advance error (v1 only; refuses v2, use `eval_teacher_forced.py`) |
| `scripts/eval_stride.py` | accuracy when several patches are drawn per transformer step (both models; it was worse for v1) |
| `scripts/first_patch_tool.py` | fit and evaluate the first-patch network (v1 and v2; the network must match the model's token format) |
| `scripts/error_map_calibration.py` | error map with conformal bound (§6.3) |

Example, representation floor for several layouts:

```bash
python scripts/measure_floor.py --manifest data/n1000k/manifest.parquet \
  --norm-stats data/n1000k/norm_stats.npz --patch-lens 32 --coarse 128 256 --merger 16
```

---

## 11. Repository layout

```text
asd/                  ET ASD files (download; see asd/README.md)
cluster/              SLURM helpers: pool generation, v1 scaling study
configs/              n1000k_2p5m_final.yaml (v1 recipe, also the base of v2)
                      layout82_overrides.yaml (v2 layout), finetune_overrides.yaml,
                      scaling_overrides.yaml, n1000k_2p5m_regression.yaml
data_generation/      NRHybSur3dq8 evaluation, sharding, sampling
datasets/             patch dataset, DataModule, normalisation
models/               transformer, flow head, Lightning module,
                      patch_layout.py (v2 tokens), first_patch_net.py
paper_figs/           paper figure scripts
pe/                   PE wrapper, ET detectors, checks, timing
scripts/              data tools, evaluation and diagnostics (§10)
tests/                pytest suite
results/protocol/     frozen evaluation protocol and audit notes
main.py               Lightning CLI (fit / validate / test; --init_weights for fine-tuning)
```

---

## 12. Known limitations and lessons

- **Window.** The training window is 5000 M before merger. For a start at about
  5 Hz this means heavy detector-frame binaries (roughly ≳ 200–300 $M_\odot$).
- **Start token.** v1 has a learned first patch. For v2 the code exists
  (`first_patch_tool.py`, §8); its network and its accuracy cost are not yet measured.
- **v2 rests on one run.** A repeat with another seed is pending.
- **The free-running accuracy is set by a tiny systematic bias** in the predicted
  phase advance (about 0.06 % of the advance). The free-running mismatch of one
  model differed 50 times between neighbouring epochs near the end of training.
  Never judge a model by a single checkpoint: settle it at low learning rate,
  average epochs, or evaluate several.
- **Recipe sensitivity.** v2 trained at batch 512 with a higher learning rate
  was much worse, and so was a fine-tune of v1 starting at 10⁻⁴. The gentle fine-tune
  at 3 × 10⁻⁵ and the self-feed were what made v2 work.
- **Precision.** Before self-feed, v2 models were 10 times worse in fp32 than in
  bf16; the averaged v2 model is better in fp32. State the precision with every
  number, and compare models in the same precision.
- **Tail.** The v2 waveforms above 10⁻³ have not been examined yet. For v1 the
  error is largest near the edge of the box ($q \gtrsim 7$,
  $\chi_{\mathrm{eff}} \gtrsim 0.6$).
- **CPU against GPU.** Single waveforms can differ slightly (rounding over many
  steps); compare statistics on one device.

---

## 13. Citation / acknowledgements

- **NRHybSur3dq8:** Varma et al., Phys. Rev. D 99, 064045 (2019).
- **gwsurrogate**, **bilby**, **nessai**, **LALSuite** developers and maintainers.
- **ET detectors and CoBA noise curves:** Branchesi et al. 2023,
  [arXiv:2303.15923](https://arxiv.org/abs/2303.15923).

Paper citation: _TBD_.
