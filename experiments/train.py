"""Recreate the synthetic experiments with CPU PyTorch in an empty output folder."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = ("transfer-v2", "geometry-probability", "transfer-v1", "box-pilot")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory outside the source tree")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--sample", action="store_true", help="First block in each study, plus the coverage check"
    )
    choice.add_argument("--all", action="store_true", help="Every published seed")
    parser.add_argument(
        "--jobs", type=int, default=1, help="Number of single-threaded CPU processes"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    root = args.output.resolve()
    if root.is_relative_to(HERE.parent):
        parser.error("Choose an output path outside the source tree.")
    root.mkdir(exist_ok=False, parents=True)
    env = os.environ.copy()
    for key in (
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        env[key] = "1"

    def run(job):
        group, index = job
        work = root / group
        work.mkdir(exist_ok=True)
        print(f"Starting {group}, block {index}", flush=True)
        subprocess.run(
            [sys.executable, "-IBu", str(HERE / "fit.py"), group, str(index)],
            cwd=work,
            env=env,
            check=True,
        )

    tasks = [
        (group, i)
        for i in range(1 if args.sample else 32)
        for group in GROUPS
        if group != "box-pilot" or i < 16
    ]
    if args.sample:
        tasks.append(("geometry-probability", "coverage"))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for _ in pool.map(run, tasks):
            pass
    print("Training finished.", flush=True)


if __name__ == "__main__":
    main()
