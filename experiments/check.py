"""Recalculate the printed estimates, intervals and box contrasts without training."""

from itertools import product
from pathlib import Path
import csv
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / "results" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def stats(x):
    delta = 2.0395134463964077 * x.std(ddof=1) / np.sqrt(32)
    return x.mean(), x.mean() - delta, x.mean() + delta


def box_matrix(records, count, row, field):
    keys = [
        (int(r["seed"]), int(r["exchanges"]), int(r["other_events"]))
        for r in records
        if int(r["boxes"]) == count and r["table_row"] == str(row)
    ]
    scores = [
        float(r[field]) for r in records if int(r["boxes"]) == count and r["table_row"] == str(row)
    ]
    n, m, start = (16, 8, 101) if count == 2 else (8, 6, 301)
    expected = [
        (s, i, j)
        for s, i, j in product(range(start, start + n), range(m), range(m))
        if (i - j) % m in (2, 5)
    ]
    assert sorted(keys) == expected
    return np.array([v for _, v in sorted(zip(keys, scores))]).reshape(n, -1)


def bootstrap(difference):
    """Resample the two axes independently, keeping all condition pairs together."""
    rng = np.random.default_rng(271828)

    def weights(n):
        return rng.multinomial(n, [1 / n] * n, 20000) / n

    n, m = difference.shape
    samples = ((weights(n) @ difference) * weights(m)).sum(1)
    return difference.mean(), *np.quantile(samples, [0.025, 0.975])


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the checks are active.")
    source = (ROOT / "imagining-the-corpus.tex").read_text(encoding="utf-8")
    tables = re.findall(r"\\begin\{table\}(.*?)\\end\{table\}", source, re.S)
    transfer, boxes = rows("transfer.csv"), rows("boxes.csv")
    assert len(tables) == 16 and len(transfer) == 375 and len(boxes) == 2272
    count, checks = 0, 0
    for table_id, table in enumerate(tables, 1):
        block = table.split(r"\midrule", 1)[1].split(r"\bottomrule")[0]
        labels = [r for r in block.splitlines() if "&" in r and re.search(r"\d\.\d", r)]
        for row_id, line in enumerate(labels, 1):
            actual = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", line)]
            expected = []
            for item in transfer:
                if int(item["table"]) != table_id or int(item["row"]) != row_id:
                    continue
                count += 1
                values = np.array([float(item[f"run_{i:02}"]) for i in range(1, 33)])
                for v, key in zip(stats(values), ["mean", "lower_95", "upper_95"]):
                    if item[key]:
                        precision = len(item[key].split(".")[1])
                        assert abs(float(item[key]) - v) <= 0.50000001 * 10 ** (-precision), (
                            table_id,
                            row_id,
                            key,
                        )
                        expected.append(float(item[key]))
            if table_id == 16:
                for size in (2, 3):
                    for field, decimals in [("accuracy_percent", 2), ("score_nats", 5)]:
                        mean = box_matrix(boxes, size, row_id, field).mean()
                        expected.append(round(float(mean), decimals))
            assert actual == expected, (table_id, row_id, expected, actual)
            checks += len(actual)
    assert count == len(transfer) and checks == 621
    print(f"{checks} printed numbers verified across all {len(tables)} tables.")
    prose = source.split(r"\label{tab:boxpilot}")[1].split(r"\paragraph{Adding the pictures.}")[1]
    numbers = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", prose.split("\n")[0])]
    for k, size in enumerate((2, 3)):
        delta = box_matrix(boxes, size, 3, "score_nats") - box_matrix(boxes, size, 2, "score_nats")
        effect = [round(float(x), 3) for x in bootstrap(delta)]
        assert effect == numbers[3 * k : 3 * k + 3]
        print(
            f"{size} boxes, change in nats with 95% interval: {effect[0]} [{effect[1]}, {effect[2]}]"
        )


if __name__ == "__main__":
    main()
