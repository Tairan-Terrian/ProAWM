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

## Data sources

The benchmark pairs **one shared trajectory bank** with three separately calibrated reference partitions.
The reference sets define what counts as a new cell. Each row below links to the input matrix used to build that partition.

| Reference features | Source | Retained PDB IDs | 64-point windows |
| --- | --- | ---: | ---: |
| [CATH 4.2](data/references/CATH.npy) | Ingraham et al. [test split](https://people.csail.mit.edu/ingraham/graph-protein-design/data/cath/chain_set_splits.json) and [chain records](https://people.csail.mit.edu/ingraham/graph-protein-design/data/cath/chain_set.jsonl) | 990 | 2,037 |
| [TS500](data/references/TS500.npy) | [ProteinInvBench release](https://github.com/A4Bio/ProteinInvBench/releases/tag/dataset_release), `TSDataset/ts500.json` | 480 | 1,652 |
| [CAMEO 2022](data/references/CAMEO.npy) | [EigenFold evaluation split](https://github.com/bjing2016/EigenFold/blob/master/splits/cameo2022.csv) and [RCSB PDB](https://www.rcsb.org/docs/programmatic-access/file-download-services) | 154 | 526 |

[`data/trajectories.npz`](data/trajectories.npz) contains numerical summaries from a frozen
[Genie](https://proceedings.mlr.press/v202/lin23a.html) SCOPe-128 sampler. Roots 0–95 are used for training and
96–143 for evaluation. Each root contains early and late states (`s60`, `s90`), six endpoint
descriptors (`end`) and two quality measurements per endpoint (`quality`).
Each state pairs 33 features of the denoised estimate with 33 from the current observation.
The two quality fields measure adjacent-distance error and minimum nonlocal distance.
The release starts from these summaries and includes no sequences, raw coordinates or generator weights.

## Preprocessing

The quick start uses the bundled `data/replay.npz`. To verify it and build a separate copy offline, run

```bash
python preprocess.py --check
python preprocess.py --output /tmp/replay.npz
```

[`preprocess.py`](preprocess.py) preserves the root split, keeps the first early state and all four late states,
and standardizes each reference matrix separately. It fits 24 K-means cells per set with 20 initializations
and seed 1237. The assignment radius is the 97.5th percentile of distances to the nearest center.
The replay file contains eight shared arrays and five arrays per reference set
(`mean`, `scale`, `center`, `count`, `radius`). Running `python preprocess.py` without flags replaces the bundled file.

<details>
<summary>Optional recovery of reference features from original files</summary>

Place the linked CATH files, [TSDataset.zip](https://github.com/A4Bio/ProteinInvBench/releases/download/dataset_release/TSDataset.zip),
`cameo2022.csv` and the corresponding lowercase `<id>.pdb.gz` files in one directory.
[`inputs.sha256`](data/references/inputs.sha256) lists the exact filenames and hashes of the original snapshot.

```bash
raw=/path/to/source-files
(cd "$raw" && sha256sum -c -) < data/references/inputs.sha256
python prepare_references.py "$raw" --output-dir /tmp/proawm-refs
python preprocess.py --references /tmp/proawm-refs --check
```

[`prepare_references.py`](prepare_references.py) visits CAMEO, TS500 and CATH in that order, retaining the first
usable chain per PDB ID. It splits Cα traces at missing points or adjacent distances outside 2.5–4.5 Å,
then centers non-overlapping windows of 64 points within each continuous segment.
Each row contains 25 distance statistics, three principal spreads and five contact fractions.
The script checks membership and row order against [`members.csv`](data/references/members.csv)
and compares the extracted matrices with the bundled features.

</details>

## Benchmark

[`proawm.py`](proawm.py) implements future outcome modeling, compositional coverage prediction and collection-aware planning.
[`run.py`](run.py) trains the model and evaluates it using the numerical state summaries, endpoint observations
and reference statistics in `data/replay.npz`. No checkpoints or additional downloads are needed.

An episode starts with six occupied cells and selects 3, 3, 4 and 4 endpoints over four rounds.
The planner receives feedback only after each selection.

| Metric | Definition |
| --- | --- |
| Cov | Number of newly occupied cells per episode |
| Hit (%) | Percentage of rounds that add at least one new cell |
| Div | Mean pairwise RMS distance over 33 standardized features of the 14 selected endpoints |

Each entry is the mean ± sample standard deviation of three disjoint 16-root block means.
Each block averages 128 seeded replay episodes.
