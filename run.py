"""Train ProAWM and reproduce its main-table row on the offline replay benchmark."""

import argparse
import os
from pathlib import Path

# Use a single host thread for the auxiliary estimators.
if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
from sklearn.metrics.pairwise import euclidean_distances

from proawm import HEAD, PLANS, PlannerConfig, ProAWM

DATA = Path(__file__).resolve().parent / "data" / "replay.npz"
CONFIGS = {
    "CATH": PlannerConfig(preferred_action=0),
    "TS500": PlannerConfig(margin=0.005),
    "CAMEO": PlannerConfig(margin=0.05, boost=0.5),
}
QUOTAS = (3, 3, 4, 4)
BLOCK_SIZE = 16
SEEDS = (9825, 9826, 9827)


def encode(endpoints, quality, atlas):
    """Assign each endpoint to a reference cell or the final rejection class."""
    x = (endpoints.astype(float).reshape(-1, 33) - atlas["mean"]) / atlas["scale"]
    distance = euclidean_distances(x, atlas["center"])
    labels = distance.argmin(1).reshape(quality.shape[:2])
    valid = (quality[..., 0] <= 0.30) & (quality[..., 1] >= 2.5)
    valid &= distance.min(1).reshape(labels.shape) <= atlas["radius"]
    n_cells = len(atlas["count"])
    labels[~valid] = n_cells
    return np.eye(n_cells + 1, dtype=np.float32)[labels], x


def episodes(seed, counts):
    """Generate 32 permutations, each with four rotations and fresh archives."""
    rng = np.random.default_rng(seed)
    order, initial = [], []
    for _ in range(32):
        permutation = rng.permutation(BLOCK_SIZE)
        for rotation in range(4):
            order.append(np.roll(permutation, -4 * rotation))
            occupied = np.zeros(len(counts), dtype=bool)
            occupied[
                rng.choice(len(counts), size=6, replace=False, p=counts / counts.sum())
            ] = True
            initial.append(occupied)
    return np.array(order).reshape(-1, 4, 4), np.array(initial)


def replay(model, coverage, outcomes, truth, coordinates, order, initial):
    """Run all episodes of one block in parallel and return mean Cov, Hit and Div."""
    archive = initial.copy()
    row = np.arange(len(order))
    hits = np.zeros(len(order))
    selected = []
    for stage, quota in enumerate(QUOTAS):
        start = archive.copy()
        remaining = sum(QUOTAS[stage + 1 :])
        roots = order[:, stage]
        actions = model.choose_plans(coverage[roots], archive, remaining)
        # Only the four slots exposed by each chosen action are visible.
        slots = PLANS[actions].reshape(len(order), -1)
        owners = np.repeat(roots, 4, axis=1)
        heads = HEAD[slots]
        visible = outcomes[owners, heads]
        state_ids = owners * 4 + heads
        shared = state_ids[:, :, None] == state_ids[:, None, :]
        available = np.ones_like(slots, dtype=bool)
        for _ in range(quota):
            choice = model.choose_slot(
                visible, shared, available, archive, start, remaining
            )
            available[row, choice] = False
            root = owners[row, choice]
            leaf = slots[row, choice]
            # Feedback is revealed only for the chosen slot, after selection.
            archive |= truth[root, leaf, :-1].astype(bool)
            selected.append(6 * root + leaf)
        hits += (archive & ~start).any(1)

    cov = (archive & ~initial).sum(1)
    hit = 100 * hits / len(QUOTAS)
    # Pairwise RMS distance over 33 standardized coordinates, all 91 pairs.
    points = coordinates[np.stack(selected, axis=1)]
    left, right = np.triu_indices(sum(QUOTAS), k=1)
    gaps = points[:, left] - points[:, right]
    div = np.sqrt(np.mean(gaps**2, axis=-1)).mean(1)
    return np.stack((cov, hit, div), axis=1).mean(0)


def evaluate(reference):
    """Fit once on 96 roots and evaluate three disjoint 16-root blocks."""
    with np.load(DATA, allow_pickle=False) as data:
        atlas = {
            key: data[f"{reference}_{key}"]
            for key in ("mean", "scale", "center", "radius", "count")
        }
        targets, _ = encode(data["train_end"], data["train_quality"], atlas)
        model = ProAWM(CONFIGS[reference]).fit(
            data["train_early"].astype(float),
            data["train_late"].astype(float),
            targets,
            atlas["count"],
        )
        # Cache pointwise predictions. Action selection never sees a hidden slot.
        coverage = model.coverage(data["test_early"].astype(float))
        outcomes = model.world.outcomes(data["test_late"].astype(float))
        endpoints, quality = data["test_end"], data["test_quality"]

    blocks = []
    for index, seed in enumerate(SEEDS):
        block = slice(index * BLOCK_SIZE, (index + 1) * BLOCK_SIZE)
        truth, coords = encode(endpoints[block], quality[block], atlas)
        order, initial = episodes(seed, atlas["count"])
        blocks.append(
            replay(
                model, coverage[block], outcomes[block], truth, coords, order, initial
            )
        )
    return np.array(blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        choices=CONFIGS,
        help="Run one reference set (default: all three)",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA-enabled PyTorch build and an NVIDIA GPU are required.")
    print(f"Training on {torch.cuda.get_device_name()}")
    print(f"{'Reference':<12}{'Cov':>16}{'Hit (%)':>16}{'Div':>16}")
    references = [args.reference] if args.reference else CONFIGS
    for reference in references:
        blocks = evaluate(reference)
        values = zip(blocks.mean(0), blocks.std(0, ddof=1), (3, 2, 3))
        cells = [f"{avg:.{digits}f} ± {sd:.{digits}f}" for avg, sd, digits in values]
        print(f"{reference:<12}" + "".join(f"{cell:>16}" for cell in cells), flush=True)


if __name__ == "__main__":
    main()
