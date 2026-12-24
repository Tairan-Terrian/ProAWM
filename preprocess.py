"""Rebuild the offline replay inputs from the released numerical summaries."""

import argparse
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent / "data"
GROUPS = ("CATH", "TS500", "CAMEO")
N_CELLS = 24


def reference_sizes():
    """Check the fixed membership list and count reference windows."""
    sizes = dict.fromkeys(GROUPS, 0)
    seen = set()
    with (DATA / "references/members.csv").open(newline="") as src:
        for row in csv.DictReader(src):
            key = row["structure_id"]
            n = int(row["windows"])
            if key in seen or n <= 0:
                raise ValueError(f"Invalid reference entry for {key}")
            seen.add(key)
            sizes[row["archive"]] += n
    return sizes


def calibrate(features):
    """Standardize a single reference set and estimate its 24 cells."""
    # Preserve the original float32 transform before float64 clustering.
    scaler = StandardScaler().fit(features)
    x = scaler.transform(features).astype(np.float64)
    km = KMeans(n_clusters=N_CELLS, n_init=20, random_state=1237).fit(x)
    nearest = km.transform(x).min(axis=1)
    return {
        "center": km.cluster_centers_,
        "mean": scaler.mean_,
        "scale": scaler.scale_,
        "radius": np.quantile(nearest, 0.975),
        "count": np.bincount(km.labels_, minlength=N_CELLS),
    }


def split_trajectories(path):
    """Keep root order and the memory layout of the benchmark inputs."""
    with np.load(path, allow_pickle=False) as src:
        np.testing.assert_array_equal(src["root"], np.arange(144))
        arrays = {k: src[k] for k in ("s60", "s90", "end", "quality")}
    shapes = {"s60": (2, 66), "s90": (4, 66), "end": (6, 33), "quality": (6, 2)}
    for name, dims in shapes.items():
        x = arrays[name]
        if x.shape != (144, *dims) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Invalid trajectory field {name}")

    result = {}
    splits = {"train": slice(0, 96), "test": slice(96, 144)}
    for split, ix in splits.items():
        # Only the first early observation is available before the branch decision.
        result[f"{split}_early"] = np.asfortranarray(arrays["s60"][ix, 0])
        result[f"{split}_late"] = np.asfortranarray(arrays["s90"][ix])
    for name in ("end", "quality"):
        for split, ix in splits.items():
            result[f"{split}_{name}"] = arrays[name][ix].copy(
                order="F" if name == "end" else "C"
            )
    return result


def build(references):
    result = split_trajectories(DATA / "trajectories.npz")
    sizes = reference_sizes()
    for group in GROUPS:
        x = np.load(references / f"{group}.npy", allow_pickle=False)
        if (
            x.shape != (sizes[group], 33)
            or x.dtype != np.float32
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"Invalid reference features for {group}")
        for key, value in calibrate(x).items():
            result[f"{group}_{key}"] = value
    return result


def check(arrays, path):
    """Allow small floating-point differences between numerical libraries."""
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(arrays):
            raise ValueError(f"Unexpected fields in {path}")
        for key, value in arrays.items():
            actual, expected = np.asarray(value), saved[key]
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                raise ValueError(f"Shape or dtype mismatch for {key}")
            if key.startswith(("train_", "test_")) or key.endswith("_count"):
                np.testing.assert_array_equal(actual, expected, err_msg=key)
            else:
                np.testing.assert_allclose(
                    actual, expected, rtol=1e-12, atol=1e-12, err_msg=key
                )
    print(f"Verified all {len(arrays)} arrays in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, default=DATA / "references")
    parser.add_argument("--output", type=Path, default=DATA / "replay.npz")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare with the output file without writing",
    )
    args = parser.parse_args()
    arrays = build(args.references)
    if args.check:
        check(arrays, args.output)
        return
    target = args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".npz", delete=False) as tmp:
        np.savez_compressed(tmp, **arrays)
    Path(tmp.name).replace(target)
    print(f"Wrote {len(arrays)} arrays to {target}")


if __name__ == "__main__":
    main()
