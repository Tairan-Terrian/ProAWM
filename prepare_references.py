"""Extract the three reference matrices from local copies of the source files."""

import argparse
import csv
import gzip
import json
import zipfile
from pathlib import Path

import numpy as np

REFERENCES = Path(__file__).resolve().parent / "data" / "references"


def read_chain(path, chain):
    """Use the first model and the first blank/A C-alpha location per residue."""
    points = {}
    with gzip.open(path, "rt", errors="replace") as source:
        for line in source:
            if line.startswith("ENDMDL"):
                break
            if (
                line.startswith("ATOM  ")
                and line[12:16].strip() == "CA"
                and line[21] == chain
                and line[16] in " A"
            ):
                points.setdefault(
                    line[22:27], [float(line[i : i + 8]) for i in (30, 38, 46)]
                )
    return np.asarray(list(points.values()), dtype=float)


def sources(raw):
    """Yield chains in the original priority order, before deduplication."""
    with (raw / "cameo2022.csv").open(newline="") as source:
        names = sorted(row["name"] for row in csv.DictReader(source))
    for name in names:
        entry, chain, _ = name.split(".")
        if len(entry) != 4 or not entry.isalnum():
            raise ValueError(f"Invalid CAMEO identifier {name}")
        yield "CAMEO", name, read_chain(raw / f"{entry.lower()}.pdb.gz", chain)

    with (
        zipfile.ZipFile(raw / "TSDataset.zip") as archive,
        archive.open("TSDataset/ts500.json") as source,
    ):
        for row in json.load(source):
            yield "TS500", row["name"], np.asarray(row["coords"], float)[:, 1, :]

    with (raw / "chain_set_splits.json").open() as source:
        test = set(json.load(source)["test"])
    with (raw / "chain_set.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            if row["name"] in test:
                yield "CATH", row["name"], np.asarray(row["coords"]["CA"], float)


def windows(points):
    """Center disjoint 64-point windows within each continuous stretch."""
    if len(points) < 64:
        return
    finite = np.isfinite(points).all(axis=1)
    gap = np.linalg.norm(np.diff(points, axis=0), axis=1)
    breaks = ~finite[1:] | ~finite[:-1] | (gap < 2.5) | (gap > 4.5)
    for run in np.split(points, np.flatnonzero(breaks) + 1):
        start = (len(run) % 64) // 2
        for i in range(start, len(run) - 63, 64):
            yield run[i : i + 64]


def descriptors(x):
    """Return 25 distance statistics, three principal spreads and five contact fractions."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[1]
    i, j = np.triu_indices(n, 1)
    distances = np.linalg.norm(x[:, i] - x[:, j], axis=2)
    separation = j - i
    features = []
    for low, high in ((2, 4), (4, 8), (8, 16), (16, 32), (32, n)):
        values = distances[:, (separation >= low) & (separation < high)]
        features.extend(
            [
                values.mean(1),
                values.std(1),
                *np.quantile(values, [0.1, 0.5, 0.9], axis=1),
            ]
        )
    centered = x - x.mean(axis=1, keepdims=True)
    variances = np.linalg.eigvalsh(centered.transpose(0, 2, 1) @ centered / n)
    features.extend(np.sqrt(np.clip(variances, 0, None)).T)
    features.extend(
        (distances[:, separation >= 8] < t).mean(1) for t in (6, 8, 10, 14, 18)
    )
    return np.array(features).T.astype(np.float32)


def extract(raw):
    """Keep the first usable chain per PDB entry across all three sets."""
    groups = {"CAMEO": [], "TS500": [], "CATH": []}
    members, seen = [], set()
    for group, name, points in sources(raw):
        entry = name[:4].lower()
        if entry in seen:
            continue
        chunks = list(windows(points))
        if chunks:
            seen.add(entry)
            groups[group].extend(chunks)
            members.append([group, entry, name, str(len(chunks))])
    with (REFERENCES / "members.csv").open(newline="") as src:
        expected = list(csv.reader(src))[1:]
    if members != expected:
        raise ValueError(
            "Membership or window count changed. Check the source files against inputs.sha256."
        )
    return {
        group: np.concatenate(
            [descriptors(rows[i : i + 128]) for i in range(0, len(rows), 128)]
        )
        for group, rows in groups.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "raw", type=Path, help="Directory containing files listed in inputs.sha256"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Optionally save verified matrices here"
    )
    args = parser.parse_args()
    matrices = extract(args.raw)
    for group, matrix in matrices.items():
        original = np.load(REFERENCES / f"{group}.npy", allow_pickle=False)
        np.testing.assert_allclose(
            matrix, original, rtol=1e-6, atol=1e-6, err_msg=group
        )
        print(f"{group}: verified {len(matrix)} windows")
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for group, matrix in matrices.items():
            np.save(args.output_dir / f"{group}.npy", matrix, allow_pickle=False)


if __name__ == "__main__":
    main()
