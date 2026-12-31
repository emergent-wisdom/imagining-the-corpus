"""Compare predictions and scores with the original CPU runs, excluding machine metadata."""

from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def files(sample):
    """Enumerate files by study design, independent of what is on disk."""
    for i in range(1 if sample else 32):
        for d, offset in [("math", 0), ("water", 10000)]:
            for part in ("results", "numeric"):
                yield f"transfer-v1/{part}/{d}-{11001 + offset + i}.npz"
            for part, first in [
                ("study", 41001),
                ("allocation", 41001),
                ("holdout", 61001),
                ("held-allocation", 61001),
            ]:
                yield f"transfer-v2/{part}/{d}-{first + offset + i}.npz"
        yield f"transfer-v1/followup/math-{31001 + i}.npz"
        for part, task, first in [
            ("fits", "gp", 81001),
            ("fits", "pg", 91001),
            ("questions", "new", 101001),
            ("edges", "edge", 111001),
            ("crossed", "cross", 111001),
        ]:
            yield f"geometry-probability/{part}/{task}-{first + i}.npz"
        if i < 16:
            for series, arms in [
                ("main", ("text", "target", "both", "describe")),
                ("quarter", ("both", "describe")),
            ]:
                for arm in arms:
                    stem = f"box-pilot/runs/{series}_test_{101 + i}_{arm}"
                    yield stem + ".npz"
                    yield stem + ".json"
            yield f"box-pilot/runs/control_{101 + i}_side.json"
        if i < 8:
            for arm in ("words", "target", "pictures", "descriptions", "side"):
                yield f"box-pilot/three/runs/{301 + i}_{arm}.json"
    if sample:
        yield "geometry-probability/questions/new-101021.npz"


def fingerprint(path):
    """Hash arrays by identity and content. Ignore file timestamps and JSON formatting."""
    h = hashlib.sha256()

    def add(key, array):
        x = np.asarray(array)
        assert x.dtype.kind in "biuf" and np.isfinite(x).all()
        header = json.dumps([key, x.shape, x.dtype.str], separators=(",", ":"))
        h.update(header.encode("ascii") + b"\n")
        h.update(x.tobytes(order="C"))

    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as raw:
            assert len(raw.files) == len(set(raw.files))
            for key in sorted(raw.files):
                add(key, raw[key])
    else:
        row = json.loads(path.read_text())
        add("grid", row["grid"])
        add("seed", row["seed"])
        metrics = row["metrics"] if "metrics" in row else row["checkpoints"]["2048"]
        for key in ("accuracy", "score"):
            add(key, metrics[key])
    return h.hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    with (HERE / "expected.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    expected = {r["file"]: r["sha256"] for r in rows}
    assert len(rows) == len(expected) and set(expected) == set(files(False))
    checked = 0
    different = []
    for name in files(args.sample):
        path = args.output / name
        if not path.is_file() or fingerprint(path) != expected[name]:
            different.append(name)
        checked += 1
    print(f"{checked - len(different)} of {checked} output files match on numerical content.")
    if different:
        print("Missing or different files:")
        print("\n".join(different))
        raise SystemExit(1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so the data checks are active.")
    main()
