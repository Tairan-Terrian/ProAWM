# ProAWM

**Branch or Wait? Agent World Models for Protein Diffusion**

ProAWM learns when to branch and which trajectories to continue under a fixed budget.
This repository reproduces the **ProAWM row of the main table** from the offline replay benchmark.

## Quick start

Tested on Linux with Python 3.10, PyTorch 2.6.0 (CUDA 12.4) and an NVIDIA RTX 3090.
From the repository root, run

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

The command fits ProAWM from scratch for all three reference sets and prints the metrics.
To run one reference set on a specific GPU, use `CUDA_VISIBLE_DEVICES=0 python run.py --reference CATH`.
Valid choices are `CATH`, `TS500` and `CAMEO`.

CUDA is required. Six of the eight softmax heads use PyTorch on the GPU for the forward and backward passes.
SciPy handles the L-BFGS-B updates. The two remaining heads, SVMs, trees and planner run on the CPU
to preserve the reference solver and summation order.

## Benchmark

[`proawm.py`](proawm.py) implements future outcome modeling, compositional coverage prediction and collection-aware planning.
[`run.py`](run.py) trains the model and evaluates it using the numerical state summaries, endpoint observations
and reference statistics in `data/replay.npz`. No checkpoints or additional downloads are needed.

Each reference set defines 24 cells over the same 96 training and 48 held-out roots.
An episode starts with six occupied cells and selects 3, 3, 4 and 4 endpoints over four rounds.
The planner receives feedback only after each selection.

| Metric | Definition |
| --- | --- |
| Cov | Number of newly occupied cells per episode |
| Hit (%) | Percentage of rounds that add at least one new cell |
| Div | Mean pairwise RMS distance over 33 standardized features of the 14 selected endpoints |

Each entry is the mean ± sample standard deviation of three disjoint 16-root block means.
Each block averages 128 seeded replay episodes.
