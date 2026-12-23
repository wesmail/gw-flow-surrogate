# Cluster helpers

Job scripts for generating the waveform pool and for the scaling study.

- Pool generation: `gen_pool.sbatch`, then `finalize_pool.sh`
- v1 scaling, 320 equal patches: `train_scaling.sbatch`, `submit_scaling.sh`
- v2 scaling, 82 tokens: `train_scaling_v2.sbatch`, `submit_scaling_v2.sh`, CPU check `smoke_scaling_v2.sh`

The commands are in the main README, sections 2 and 8.

Edit `env.sh` once for your site: the micromamba environment, `POOL`, and the reference manifest and normalisation files. Also set the `#SBATCH --partition` and `--account` lines in the `.sbatch` files.
