"""Rebuild both results files from saved predictions and box-family scores."""

import argparse
import csv
import io
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tables  # noqa: E402  (allow use with Python isolated mode)


def render(rows):
    stream = io.StringIO()
    csv.writer(stream, lineterminator="\n").writerows(rows)
    return stream.getvalue()


def reference(name, sample):
    text = (HERE.parent / "results" / name).read_text(encoding="utf-8")
    if not sample:
        return text
    data = list(csv.reader(io.StringIO(text)))
    if name == "boxes.csv":
        return render([data[0]] + [r for r in data[1:] if r[3] in ("101", "301")])
    # A single run has no confidence interval. Score only the per-run column.
    return [[*row[:6], row[9]] for row in data[1:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Output of train.py or unpacked predictions")
    parser.add_argument("--sample", action="store_true", help="Check first block of each study")
    parser.add_argument("--save", type=Path, help="Write regenerated CSVs in a new directory")
    args = parser.parse_args()
    if args.save:
        if args.save.resolve().is_relative_to(HERE.parent):
            parser.error("Choose a results path outside the source tree.")
        args.save.mkdir(exist_ok=False, parents=True)
    regenerated = {
        "transfer.csv": tables.transfer(args.input, 1 if args.sample else 32),
        "boxes.csv": tables.boxes(args.input, args.sample),
    }
    failed = []
    for name, rows in regenerated.items():
        text = render(rows)
        if args.save:
            (args.save / name).write_bytes(text.encode("utf-8"))
        actual = text
        expected = reference(name, args.sample)
        if args.sample and name == "transfer.csv":
            actual = [[*r[:6], r[9]] for r in list(csv.reader(io.StringIO(text)))[1:]]
        if actual == expected:
            kind = "sample values" if args.sample else "all rows"
            print(f"{name} matches ({kind}, {len(rows) - 1} records).")
        else:
            failed.append(name)
            a, b = (
                (actual.splitlines(), expected.splitlines())
                if isinstance(actual, str)
                else (actual, expected)
            )
            print(
                f"{name} differs. New and published row counts including any header: {len(a)}, {len(b)}"
            )
            for row, (u, v) in enumerate(zip(a, b), 1):
                if u != v:
                    print(f"First mismatch at row {row}:\nnew {str(u)[:240]}\nold {str(v)[:240]}")
                    break
    if failed:
        raise SystemExit(
            "Check version and hardware differences. Use --save to inspect the new numbers."
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so the data checks are active.")
    main()
