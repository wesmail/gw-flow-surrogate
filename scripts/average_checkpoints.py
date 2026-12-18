#!/usr/bin/env python
"""Average the weights of several checkpoints of ONE training run. No training.

Why: late in training the weights still wander a little from epoch to epoch.
The mismatch of this model is set by a tiny systematic bias of the phase
advance (the "lean"), and that bias wanders with the weights: one epoch leans
forward, another backward. Averaging the weights of the last few epochs
averages the wander out (the idea of "stochastic weight averaging" and of the
EMA weights commonly used for diffusion / flow models).

Only valid for checkpoints close to each other: the last epochs of one run, at
a low learning rate. Averaging different runs or early epochs gives nonsense.

The result is a normal checkpoint: the LAST given file with its weights
replaced by the average. Evaluate it like any other checkpoint.

    python scripts/average_checkpoints.py --out logs/dev/layout82_b128/avg_36_40.ckpt \\
        logs/dev/layout82_b128/version_0/checkpoints/epoch-epoch=03{6,7,8,9}.ckpt \\
        logs/dev/layout82_b128/version_0/checkpoints/epoch-epoch=040.ckpt
"""
from __future__ import annotations

import argparse

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+", help="epoch checkpoints of one run, oldest first")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    # Own training checkpoints: they hold hyper-parameters as Python objects, so weights_only=False.
    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in a.checkpoints]
    states = [c["state_dict"] for c in ckpts]
    if any(s.keys() != states[0].keys() for s in states):
        raise SystemExit("the checkpoints hold different parameters: not the same model")

    avg, spread = {}, []
    for key, last in states[-1].items():
        if last.is_floating_point():                       # weights: plain mean, computed in float64
            stack = torch.stack([s[key].double() for s in states])
            avg[key] = stack.mean(0).to(last.dtype)
            if last.numel() > 1:                           # how far the epochs are apart, relative to the weight size
                spread.append(float(stack.std(0).norm() / stack.mean(0).norm().clamp_min(1e-30)))
        else:                                              # integer / bool buffers (flags, counters): keep the last
            avg[key] = last.clone()

    out = dict(ckpts[-1])                                  # everything else (settings, step count) from the last file
    out["state_dict"] = avg
    out["averaged_from"] = list(a.checkpoints)
    torch.save(out, a.out)

    steps = [c.get("global_step") for c in ckpts]
    print(f"averaged {len(ckpts)} checkpoints (steps {steps})")
    print(f"typical epoch-to-epoch spread of a weight tensor: {100 * sorted(spread)[len(spread) // 2]:.2f}% of its size")
    print("->", a.out)


if __name__ == "__main__":
    main()
