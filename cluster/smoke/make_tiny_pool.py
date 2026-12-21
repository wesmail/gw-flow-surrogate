"""Tiny two-shard pool (60 chirp-like waveforms, 769 samples) for cluster/smoke_scaling_v2.sh."""
import sys, numpy as np, pandas as pd, h5py
sys.path.insert(0, ".")
from datasets.waveform_dataset import compute_norm_stats
from pathlib import Path
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
T = 24 * 32 + 1; t = np.linspace(-1500.0, 60.0, T); rng = np.random.default_rng(0)
n = 60
theta = rng.uniform([1, -0.8, -0.8], [8, 0.8, 0.8], (n, 3)).astype(np.float32)
la = np.empty((n, 1, T), np.float32); ph = np.empty((n, 1, T), np.float32)
for i, (q, c1, c2) in enumerate(theta):
    w0 = 0.02 * (1.0 + 0.05 * q + 0.02 * c1); w = w0 * (1.0 + 0.0002 * np.maximum(t, -800.0))
    ph[i, 0] = np.cumsum(w) * (t[1] - t[0])
    la[i, 0] = np.log(1.0 + (0.3 + 0.05 * q) * np.exp(-(t / 80.0) ** 2)) - 2.0 + 0.01 * c2
rows = []
for s in range(2):                                   # two shards, as the real pool has many
    h5 = out / f"waveforms_{s:05d}.h5"; sl = slice(30 * s, 30 * s + 30)
    with h5py.File(h5, "w") as f:
        f["t"] = t; f["log_a"] = la[sl]; f["phi"] = ph[sl]; f["theta"] = theta[sl]; f["ref_phase"] = np.zeros(30, np.float32)
    for r in range(30):
        rows.append(dict(file_path=str(h5.resolve()), row_index=r, q=theta[30*s+r, 0], chi1z=theta[30*s+r, 1], chi2z=theta[30*s+r, 2]))
man = pd.DataFrame(rows)
man["split"] = (["train"] * 20 + ["val"] * 4 + ["test"] * 6) * 2
man.to_parquet(out / "manifest.parquet")
compute_norm_stats(out / "manifest.parquet", out / "norm_stats.npz", 32, max_samples=0)
print("pool ok", len(man))
