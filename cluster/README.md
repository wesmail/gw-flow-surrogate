# Cluster helpers for the data-scaling study

Job scripts for generating the waveform pool and for the data-scaling study:
v1 (`train_scaling.sbatch`, `submit_scaling.sh`) and v2 (`train_scaling_v2.sbatch`,
`submit_scaling_v2.sh`, CPU check `smoke_scaling_v2.sh`).
The commands are in the main README:
[data generation](../README.md#3-data-generation) and
[scaling study](../README.md#7-scaling-study).

Edit `env.sh` (and the `#SBATCH --partition` / `--account` lines in the `.sbatch`
files) once for your site.

