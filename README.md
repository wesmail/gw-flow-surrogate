# Gravitational-wave surrogate

This repository trains a neural surrogate for the (2,2) mode of aligned-spin binary black-hole waveforms. The reference waveforms come from NRHybSur3dq8. The model reads the source parameters \(\theta = (q, \chi_{1z}, \chi_{2z})\) and generates the waveform one token at a time.

The current model, called v2 below, uses 82 tokens. An earlier model, v1, used 320 equal patches. Both are trained and evaluated with the commands in this file.

Follow the sections in order. Every command is run from the repository root. The waveform pool, the checkpoints, and the result files are produced by these commands. Git does not store them.

## What you need

- A Linux machine with a CUDA GPU for training, evaluation, and the figures.
- Python 3.11 or newer.
- About 170 GB of disk for the full waveform pool.
- For parameter estimation only: bilby, nessai, LALSuite, and the LAL surrogate data file.

Two Python environments are used:

| Environment | Used for |
|---|---|
| training environment | generation, training, evaluation, figures |
| PE environment | parameter estimation (`gwsurrogate`, bilby, nessai, LALSuite, CUDA PyTorch) |

## 1. Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install pytest
python -c "import torch; print(torch.cuda.is_available())"
pytest -q tests
```

`requirements.txt` does not pin a CUDA build of PyTorch. Install the CUDA build that matches the driver before training.

Download the NRHybSur3dq8 data file once:

```bash
python scripts/gen_shard.py download
```

The Einstein Telescope noise curves are described in [`asd/README.md`](asd/README.md). The parameter-estimation runs use `asd/ET_HFLF_cryo_15km.txt`.

For the LAL check in parameter estimation, download `NRHybSur3dq8_lal_v1.0.h5` from [Zenodo record 14999310](https://zenodo.org/records/14999310) and set:

```bash
export LAL_DATA_PATH=/path/to/lal_data_dir
```

## 2. Generate the waveform pool

The pool has four parts, all on the same time grid, \(t/M\) from \(-5000\) to \(130\) with spacing \(0.5\,M\):

| Split | Count | Parameters |
|---|---:|---|
| train | 1,000,000 | scrambled Sobol sequence in \(q \in [1, 8]\), \(\lvert\chi_{iz}\rvert \le 0.8\) |
| validation | 100,000 | the next points of the same Sobol sequence |
| test | 5,000 | independent uniform draws in the same box |
| OOD | 500 | \(q \in [8, 10]\), \(\lvert\chi_{iz}\rvert \in [0.8, 0.9]\) |

The test waveforms are written into the same shards as the training waveforms. What is separate is the parameter draw.

### One machine

```bash
python -m data_generation.cli generate \
  --output-dir data/n1000k \
  --n-train 1000000 --n-test 5000 --n-ood 500 \
  --n-files 64 --val-fraction 0.1 --seed 42
```

This writes HDF5 shards, `data/n1000k/manifest.parquet`, and `data/n1000k/norm_stats.json`. Training reads `norm_stats.npz`, so write that file once from every training waveform:

```bash
python - <<'PY'
from datasets.waveform_dataset import compute_norm_stats
compute_norm_stats("data/n1000k/manifest.parquet", "data/n1000k/norm_stats.npz",
                   patch_len=32, max_samples=0)
PY
```

Keep this `norm_stats.npz`. Later runs reuse it.

The full pool takes many CPU-days on one machine. Use the cluster path for the production pool.

### Cluster

Edit `cluster/env.sh` and the `#SBATCH` lines in `cluster/gen_pool.sbatch`. Copy the laptop files to:

- `data/ref/n1000k_manifest.parquet`
- `data/ref/norm_stats.npz`

```bash
python scripts/gen_shard.py plan \
  --infer-from data/ref/n1000k_manifest.parquet \
  --reference  data/ref/n1000k_manifest.parquet
sbatch --array=0-63 cluster/gen_pool.sbatch
bash cluster/finalize_pool.sh
```

`finalize_pool.sh` merges the shard manifests, checks them against the reference, copies the frozen normalisation file, and writes the nested training manifests used by the scaling study. Then write the layout statistics for that pool:

```bash
source cluster/env.sh
python scripts/make_layout_stats.py --config configs/layout82_overrides.yaml \
  --manifest "$POOL/manifest.parquet" --norm-stats "$POOL/norm_stats.npz" \
  --out "$POOL/layout82_stats.npz"
```

A pool generated on another machine can differ from the laptop pool, so train and evaluate on one pool.

A second test set, `data/fresh_test_s2026`, has 5,000 test waveforms and 1 validation waveform. The regression ablation evaluates on it. This repository does not contain the command that generated that set.

## 3. Look at the data

```bash
python scripts/eda_pool.py --manifest data/n1000k/manifest.parquet
```

This prints the split sizes and parameter ranges, and writes:

- `paper_figs/out/eda_coverage.pdf`
- `paper_figs/out/eda_waveforms.pdf`
- `paper_figs/out/eda_cycles.pdf`

The cycle plot uses 400 test waveforms. On that sample the cycle count runs from 33 to 56, and it rises with \(q\) and with \(\chi_{\mathrm{eff}}\).

## 4. Train the v2 model

v2 cuts each waveform into 82 tokens:

| Zone | Patches | Samples per patch |
|---|---:|---:|
| inspiral | 35 | 256 |
| late inspiral | 29 | 32 |
| merger | 13 | 16 |
| ringdown | 5 | 32 |

Each token still stores 32 phase values. The network has about 3.1 million parameters.

### 4.1 Layout statistics

```bash
python scripts/make_layout_stats.py --config configs/layout82_overrides.yaml \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz
```

This writes `data/n1000k/layout82_stats.npz`. Training needs that file. A finished checkpoint already stores the same statistics, so evaluation of that checkpoint does not need the file.

### 4.2 Main training

```bash
DATA=data/n1000k
D="--data.manifest_path $DATA/manifest.parquet --data.norm_stats_path $DATA/norm_stats.npz \
   --model.layout_stats_path $DATA/layout82_stats.npz"

python main.py fit -c configs/n1000k_2p5m_final.yaml -c configs/layout82_overrides.yaml $D \
  --trainer.logger.init_args.name layout82_b128
```

The recipe is batch 128, 320,333 steps, and a cosine learning rate from \(3 \times 10^{-4}\) to \(3 \times 10^{-5}\). On an RTX 4090 Laptop this takes about 4.4 hours. This run supplies the weights for the fine-tune.

The checkpoint is:

```text
logs/dev/layout82_b128/version_0/checkpoints/last.ckpt
```

If `version_0` already exists, Lightning writes `version_1`. Use the directory that the run actually created.

### 4.3 Self-feed fine-tune

```bash
DATA=data/n1000k
D="--data.manifest_path $DATA/manifest.parquet --data.norm_stats_path $DATA/norm_stats.npz \
   --model.layout_stats_path $DATA/layout82_stats.npz"
MAIN=logs/dev/layout82_b128/version_0/checkpoints/last.ckpt
python main.py fit -c configs/n1000k_2p5m_final.yaml -c configs/layout82_overrides.yaml \
  -c configs/finetune_overrides.yaml $D --init_weights $MAIN --seed_everything 2 \
  --model.self_feed_prob 0.5 --model.self_feed_scale 4 \
  --trainer.max_steps 78130 --model.max_steps 78130 \
  --trainer.logger.init_args.name layout82_recipe_long
```

`--init_weights` copies the weights only. Do not use `--ckpt_path` here: that would resume the old optimizer and schedule.

During fine-tuning, half of the history tokens are replaced by the model's own predictions, with the error multiplied by 4. The targets stay the true tokens.

### 4.4 Average the last three epochs

```bash
C=logs/finetune/layout82_recipe_long/version_0/checkpoints
python scripts/average_checkpoints.py --out $C/avg_7_9.ckpt \
  "$C/epoch-epoch=007.ckpt" "$C/epoch-epoch=008.ckpt" "$C/epoch-epoch=009.ckpt"
```

The released copy of this averaged model is `models_release/layout82_v1.ckpt`. The commands below use that file. After a new training run, replace it with `$C/avg_7_9.ckpt`.

## 5. Evaluate

The test split has 5,000 waveforms. Rows 0–999 are the tuning rows. Rows 1000–4999 are the held-out rows used for the reported numbers.

The frozen protocol is:

- start from the true first token
- 12 Euler steps, one sample, seed 1234
- PCHIP amplitude reconstruction
- mismatch over the full waveform, optimised over time and phase
- fp32 network, fp64 reconstruction

```bash
FT=models_release/layout82_v1.ckpt
python paper_figs/fig_context_fraction.py eval --checkpoint "$FT" \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --split test --n-waveforms 5000 --fractions 0 \
  --n-steps 12 --mean-of 1 --seed 1234 --amp-mode pchip \
  --out results/headline_82_avg79.csv
python scripts/headline_table.py results/headline_82_avg79.csv --latex
```

The evaluation writes `results/headline_82_avg79.csv` and a `.json` sidecar with the same stem. Later figure scripts read that sidecar.

`headline_table.py` prints the held-out median, the tuning median, the held-out median for \(\chi_{\mathrm{eff}} > 0.4\), and the gauge-fixed mismatch, each with a bootstrap interval.

The error budget, including the representation floor and the teacher-forced error, is:

```bash
python scripts/eval_teacher_forced.py --checkpoint "$FT" \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --first-row 1000 --n-waveforms 4000 --n-steps 12 \
  --out results/tf_82_avg79_fp32_heldout.csv
```

## 6. Paper figures

Set the model once:

```bash
FT=models_release/layout82_v1.ckpt
MAN=data/n1000k/manifest.parquet
NORM=data/n1000k/norm_stats.npz
```

Figures are written to `paper_figs/out/`.

### Waveform

```bash
python paper_figs/fig_waveform.py --checkpoint "$FT" \
  --manifest "$MAN" --norm-stats "$NORM" \
  --eval-csv results/headline_82_avg79.csv --out fm_waveform_82
```

### Phase and amplitude error

```bash
python paper_figs/fig_dephasing.py --checkpoint "$FT" \
  --manifest "$MAN" --norm-stats "$NORM" \
  --eval-csv results/headline_82_avg79.csv --out fm_dephasing_82
```

### Error map

```bash
python paper_figs/fig_param_map.py results/headline_82_avg79.csv \
  --rows headline --out fm_param_map_82
```

### Error prediction

```bash
python scripts/error_map_calibration.py --csv results/headline_82_avg79.csv \
  --n-cal 1000 --out results/error_map_82.csv --fig-out fm_error_map_82
```

### Accuracy against the length of the true start

```bash
python paper_figs/fig_context_fraction.py eval --checkpoint "$FT" \
  --manifest "$MAN" --norm-stats "$NORM" \
  --split test --n-waveforms 1000 --fractions 0 0.25 0.5 0.75 \
  --n-steps 12 --mean-of 1 --seed 1234 --amp-mode pchip \
  --out results/context_82.csv
python paper_figs/fig_context_fraction.py plot results/context_82.csv --name fm_context_82
```

### Sample-spread calibration

```bash
python paper_figs/fig_calibration.py eval --checkpoint "$FT" \
  --manifest "$MAN" --norm-stats "$NORM" \
  --eval-csv results/headline_82_avg79.csv \
  --S 8 --n-waveforms 1000 --out results/calibration_82_avg79.csv
python paper_figs/fig_calibration.py plot results/calibration_82_avg79.csv --out fm_calibration_82
```

### Speed

The timing below uses the learned first token, so its cost is included.

```bash
python scripts/first_patch_tool.py fit --checkpoint "$FT" \
  --manifest "$MAN" --norm-stats "$NORM" \
  --n-train 20000 --out models_release/first_patch_82.pt

python paper_figs/fig_speed_frontier.py time --checkpoint "$FT" \
  --manifest "$MAN" --norm-stats "$NORM" \
  --first-patch models_release/first_patch_82.pt \
  --steps 6 8 10 12 15 20 40 80 --batch-sizes 1 16 64 256 1024 \
  --out results/speed_82.csv

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python paper_figs/fig_speed_frontier.py ref --manifest "$MAN" \
  --n 50 --out results/speed_nrhybsur_82.json

python paper_figs/fig_speed_frontier.py ref --manifest "$MAN" \
  --n 50 --processes 32 --out results/speed_nrhybsur_82_allcores.json
```

The accuracy points of the speed figure come from a step scan on the tuning rows, with the learned first token:

```bash
mkdir -p results/sampler_82
for K in 6 8 10 12 15 20 40 80; do
  python paper_figs/fig_context_fraction.py eval --checkpoint "$FT" \
    --manifest "$MAN" --norm-stats "$NORM" \
    --first-patch models_release/first_patch_82.pt \
    --split test --n-waveforms 1000 --fractions 0 \
    --n-steps "$K" --mean-of 1 --seed 1234 --amp-mode pchip \
    --out results/sampler_82/K${K}_M1.csv
done

python paper_figs/fig_speed_frontier.py plot results/speed_82.csv \
  --ref results/speed_nrhybsur_82.json \
  --ref-all results/speed_nrhybsur_82_allcores.json \
  --acc-glob "results/sampler_82/K*_M1.csv" --frozen-steps 12 \
  --out fm_speed_82
```

Check the learned first token on the tuning rows before using it:

```bash
python scripts/first_patch_tool.py eval --checkpoint "$FT" \
  --first-patch models_release/first_patch_82.pt \
  --manifest "$MAN" --norm-stats "$NORM" \
  --n-waveforms 1000 --n-steps 12 --out results/first_patch_82_eval.csv
```

## 7. Parameter estimation

Use the PE environment. The eight runs are SNR 15, 30, 60, and 120, each for NRHybSur3dq8 and for the surrogate.

```bash
export FT=models_release/layout82_v1.ckpt
export LAL_DATA_PATH=/path/to/lal_data_dir

python pe/check_wrapper.py --checkpoint "$FT" \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --asd asd/ET_HFLF_cryo_15km.txt \
  --first-patch models_release/first_patch_82.pt \
  --out results/pe_v2_check.json

python pe/run_pe.py --model fm --snr 30 --test --checkpoint "$FT" \
  --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \
  --asd asd/ET_HFLF_cryo_15km.txt \
  --first-patch models_release/first_patch_82.pt

FT="$FT" OUT=results/pe_v2 EXTRA="--first-patch models_release/first_patch_82.pt" \
  bash pe/run_all_pe.sh

python paper_figs/fig_pe.py --results results/pe_v2 \
  --check-json results/pe_v2_check.json --out fm_pe_82
```

Each run writes `results/pe_v2/<model>_snr<snr>/`. An interrupted nessai run resumes from that directory. The figure script writes `paper_figs/out/fm_pe_82_corner_snr15.pdf` and the same for SNR 30, 60, and 120, plus `paper_figs/out/fm_pe_82_vs_snr.pdf`.

## 8. Scaling study

The scaling sizes are 16k, 40k, 100k, 251k, 631k, and 1M. Every size uses the same validation set, the same test rows 0–999, the same frozen statistics, and 320,333 main-training steps.

For v2, each size has one main run with seed 42, then three self-feed fine-tunes with seeds 1, 2, and 3. The fine-tune averages steps 62,504, 70,317, and 78,130.

```bash
python scripts/make_subset_manifests.py --manifest data/n1000k/manifest.parquet \
  --sizes 16000 40000 100000 251000 631000 1000000
```

On the cluster, after `cluster/env.sh` points at the pool and `$POOL/layout82_stats.npz` exists:

```bash
bash cluster/smoke_scaling_v2.sh
DRY=1 bash cluster/submit_scaling_v2.sh
bash cluster/submit_scaling_v2.sh
```

The default submit covers 16k through 631k. The 1M jobs are submitted separately. If the 1M main checkpoint is missing, that submit trains it:

```bash
SIZES="1000000" FT_SEEDS="1 2 3" bash cluster/submit_scaling_v2.sh
```

The jobs write `logs/scaling_v2/N<N>/ft_seed<S>/checkpoints/avg_7_9.ckpt`. The published 1M point used the laptop models: seed 2 is `models_release/layout82_v1.ckpt`, and seed 1 is `logs/finetune/layout82_recipe_long_seed1/version_0/checkpoints/avg_7_9.ckpt`. `scripts/run_scaling_v2.py` looks for those two 1M files, and for the three fine-tunes of each smaller size.

After those checkpoints are in place:

```bash
python scripts/run_scaling_v2.py
```

This evaluates any missing model, writes `results/paper/scaling_summary_v2.csv`, and writes `paper_figs/out/fm_scaling_82.pdf`.

The v1 scaling study uses the same sizes and seed 0:

```bash
DRY=1 bash cluster/submit_scaling.sh
bash cluster/submit_scaling.sh
python scripts/make_scaling_summary.py --glob 'results/scaling/N*_seed*.csv' \
  --out results/paper/scaling_summary.csv
python paper_figs/fig_scaling_final.py --summary results/paper/scaling_summary.csv \
  --flagship-seed 0 --seed-label seed
```

## 9. Train the v1 model

v1 is the same network with 320 patches of 32 samples.

```bash
python main.py fit --config configs/n1000k_2p5m_final.yaml
```

The paper checkpoint is the end of the 320,333-step schedule, `last.ckpt` of that run. Evaluate it with the same protocol as section 5.

The regression-head ablation repeats the v2 recipe with `--model.head_mode regression`:

```bash
bash run_regression_ablation.sh
```

That script stops if `logs/dev/layout82_b128_reg` or `logs/finetune/layout82_recipe_long_reg` already exists.

## 10. Repository layout

```text
asd/                  ET noise curves
cluster/              SLURM jobs for pool generation and scaling
configs/              training recipes
data_generation/      NRHybSur3dq8 sampling and shard writing
datasets/             waveform dataset and normalisation
models/               network, flow head, v2 patch layout
paper_figs/           figure scripts; outputs go to paper_figs/out/
pe/                   parameter estimation
scripts/              data, training helpers, evaluation
tests/                pytest suite
main.py               training entry point
```

Optional diagnostics, not required for the figures above:

| Script | Role |
|---|---|
| `scripts/measure_floor.py` | representation error of a patch layout |
| `scripts/eval_stride.py` | accuracy when several patches are drawn per step |
| `scripts/measure_dphi_bias.py` | phase-advance bias of a v1 checkpoint |
| `scripts/train_numerics.py` | run another script under bf16 autocast |
| `scripts/scaling_diagnosis.py` | lean and scatter of a scaling checkpoint |

## 11. Limits

- The training window starts 5000 M before merger. In a detector this corresponds to heavy binaries.
- The headline evaluation starts from the true first token. The learned first token is a separate check.
- Quote the precision with every mismatch. The averaged v2 model is evaluated in fp32.
- A single late checkpoint can move a lot. The reported v2 model is the average of fine-tune epochs 7, 8, and 9.

## References

- NRHybSur3dq8: Varma et al., Phys. Rev. D 99, 064045 (2019).
- Einstein Telescope noise curves: Branchesi et al. 2023, [arXiv:2303.15923](https://arxiv.org/abs/2303.15923).
