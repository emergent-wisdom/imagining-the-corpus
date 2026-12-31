"""Construct the two numerical tables of run-level results from the synthetic experiments."""

from itertools import product
import json

import numpy as np

import metrics


def transfer(root, runs):
    """Build all 375 estimates. The caller chooses one or all 32 blocks."""
    res = metrics.initial(root / "transfer-v1", runs)
    condition = metrics.exceptions(root / "transfer-v2", runs)
    rain = metrics.rain(root / "geometry-probability", runs)
    pub = []

    def report(tab, row, label, head, unit, seed, x, prec, ci=False):
        a = np.asarray(x, dtype=float)
        assert a.shape == (runs,) and np.all(np.isfinite(a))
        m = a.mean()
        vals = [m]
        if ci and runs == 32:
            half = 2.0395134463964077 * a.std(ddof=1) / 32**0.5
            vals.extend([m - half, m + half])
        printed = [format(v, "." + str(prec) + "f") for v in vals]
        pub.append(
            [tab, row, label, head, unit, seed]
            + printed
            + [""] * (3 - len(vals))
            + [repr(float(v)) for v in a]
        )

    def diff(tab, row, label, head, unit, seed, x, prec):
        report(tab, row, label, head, unit, seed, x, prec, ci=True)

    # Arithmetic and tanks, including the follow-up on wording and visible changes.
    def first(d, g, k="full", t=None):
        if t is None:
            return (first(d, g, k, 0) + first(d, g, k, 1)) / 2
        return res[d, (k, g, t)]

    for idx, (d, domain, seed) in enumerate(
        [("math", "Arithmetic", 11001), ("water", "Tanks", 21001)]
    ):
        cur = first(d, 0)
        for i, g in enumerate(["Shared", "Switched", "By book"]):
            row = idx * 3 + i + 1
            label = domain + " / " + g
            x = first(d, i)
            report(1, row, label, "Log score", "nats", seed, x[:, 0], 3)
            for j, k in enumerate(["Exact", "Move", "Copy", "Both verbs"], 1):
                report(1, row, label, k, "percent", seed, x[:, j] * 100, 1)
            if i:
                diff(1, row, label, "Shared minus row", "nats", seed, cur[:, 0] - x[:, 0], 4)
        for j, (label, k, t) in enumerate(
            [
                ("Strip", "full", 0),
                ("Bars", "full", 1),
                ("Picture targets only", "target", None),
                ("Words alone at test", "words", None),
            ]
        ):
            for i, comp in enumerate(("Switched", "By book"), 1):
                diff(
                    7,
                    idx * 4 + j + 1,
                    domain + " / " + label,
                    "Shared minus " + comp,
                    "nats",
                    seed,
                    (first(d, 0, k, t) - first(d, i, k, t))[:, 0],
                    3,
                )
        for i, (label, x) in enumerate(
            zip(
                (
                    "Words alone",
                    "Picture targets",
                    "Picture inputs and targets",
                    "Hidden at test",
                    "Last picture only",
                    "Number inputs and picture targets",
                ),
                [
                    res[d, "words"],
                    first(d, 0, "target"),
                    cur,
                    first(d, 0, "words"),
                    first(d, 0, "last"),
                    first(d, 0, "numeric"),
                ],
            ),
            1,
        ):
            report(8, i, label, domain + " score", "nats", seed, x[:, 0], 3)
            report(8, i, label, domain + " accuracy", "percent", seed, x[:, 1] * 100, 1)
    cells = np.array(
        [
            [(res["check", (r, k, 0)] + res["check", (r, k, 1)]) / 2 for k in range(3)]
            for r in range(3)
        ]
    )
    for i, ax in enumerate([1, 0]):
        for j, k in enumerate(("Other notation", "By book"), 1):
            label = ["Regrouping", "Totals can change"][i] + " / " + k
            z = cells.mean(axis=ax)
            delta = z[0] - z[j]
            diff(2, i * 2 + j, label, "Score difference", "nats", 31001, delta[:, 0], 4)
            diff(
                2,
                i * 2 + j,
                label,
                "Exact accuracy difference",
                "points",
                31001,
                delta[:, 1] * 100,
                2,
            )
    for i, label in enumerate(["Regroup", "Two adjustments", "Varied by book"]):
        for j, k in zip([1, 2, 0], ["Balanced", "Varied", "Can change"]):
            report(9, i + 1, label, k + " accuracy", "percent", 31001, cells[i, j, :, 1] * 100, 1)
            report(9, i + 1, label, k + " score", "nats", 31001, cells[i, j, :, 0], 4)

    # Held count pairs and illustration allocation.

    for row, (h, d) in enumerate(product((False, True), ("math", "water")), 1):
        label = (
            ("New pairs" if h else "Standard") + " / " + ("Arithmetic" if d == "math" else "Tanks")
        )
        seed = 41001 + (10000 if d == "water" else 0) + (20000 if h else 0)

        def get(*args, **kwargs):
            return condition(h, d, *args, **kwargs)

        alloc = [get("allocation", g) for g in ["rule", "exception", "split", "paired"]]
        for a, k in zip(alloc, ["Transfers", "Increases", "Across cases", "Within a case"]):
            report(3, row, label, k, "percent", seed, a[:, 1] * 100, 2)
        diff(
            3,
            row,
            label,
            "Across cases minus transfers",
            "points",
            seed,
            (alloc[2] - alloc[0])[:, 1] * 100,
            2,
        )
        for i, k in enumerate(["whole", "fixed"]):
            title = ["Whole books", "Same paths"][i]
            x = [get(k, g) for g in ["shared", "switched", "book"]]
            for a, b in zip(x, ["Shared", "Switched", "By book"]):
                report(4, row + i * 4, title + " / " + label, b, "percent", seed, a[:, 1] * 100, 1)
            for j, g in enumerate(("switched", "book"), 1):
                head = "Shared minus " + ["Switched", "By book"][j - 1]
                diff(
                    4,
                    row + i * 4,
                    title + " / " + label,
                    head,
                    "nats",
                    seed,
                    x[0][:, 0] - x[j][:, 0],
                    3,
                )
            if h:
                continue
            z = [get("whole", "none", "text")] + [get(k, c=g) for g in ("target", "full", "hidden")]
            for a, b in zip(z, ["Words", "Targets", "Full", "Hidden"]):
                report(
                    11,
                    (row - 1) * 2 + i + 1,
                    title + " / " + label,
                    b,
                    "percent",
                    seed,
                    a[:, 1] * 100,
                    1,
                )
            diff(
                11,
                (row - 1) * 2 + i + 1,
                title + " / " + label,
                "Full minus targets",
                "points",
                seed,
                (z[2] - z[1])[:, 1] * 100,
                2,
            )
        for i, k in enumerate(["Strip", "Bars"]):
            for j, g in enumerate(("switched", "book")):
                delta = get("whole", t=i) - get("whole", g, t=i)
                diff(
                    10,
                    (row - 1) * 2 + i + 1,
                    label + " / " + k,
                    "Shared minus " + ["Switched", "By book"][j],
                    "nats",
                    seed,
                    delta[:, 0],
                    3,
                )
        for k, b in zip(("rule", "exception", "mix"), ("Transfers", "Increases", "Mixture")):
            report(12, row, label, b, "percent", seed, get(k)[:, 1] * 100, 2)
        for j, g in enumerate(("switched", "book")):
            delta = (get("mix") - get("rule")) - (get("mix", g) - get("rule", g))
            diff(
                12,
                row,
                label,
                "Change in advantage over " + ["Switched", "By book"][j],
                "points",
                seed,
                delta[:, 1] * 100,
                2,
            )
        for j, k in enumerate(("Transfers only", "Increases only")):
            delta = alloc[2] - alloc[j]
            for m, n in enumerate(["Move", "Copy", "Both verbs"], 2):
                report(
                    13,
                    (row - 1) * 2 + j + 1,
                    label + " / " + k,
                    n,
                    "points",
                    seed,
                    delta[:, m] * 100,
                    2,
                )
            diff(
                13,
                (row - 1) * 2 + j + 1,
                label + " / " + k,
                "Score difference",
                "nats",
                seed,
                delta[:, 0],
                3,
            )

    # Probability after geometry.

    book_names = ["Shared", "By book", "Switched", "Words alone in geometry"]
    book_codes = ["shared", "mixed", "rotated", "source_text"]
    for row, (code, title) in enumerate(zip(book_codes, book_names), 1):
        for k, hd in zip(
            ("union", "overlap", "both", "paired"), ("At least one", "Both days", "Joint", "Paired")
        ):
            report(5, row, title, hd, "percent", 81001, rain("gp", code, k) * 100, 2)
        if row > 1:
            diff(
                5,
                row,
                title,
                "Shared minus row",
                "nats",
                81001,
                rain("gp", "shared", "logp") - rain("gp", code, "logp"),
                3,
            )
    for row, (pol, k) in enumerate(product(["direct", "inverse"], ["union", "overlap", "both"]), 1):
        title = (
            ("Wet" if pol == "direct" else "Dry")
            + " Sundays / "
            + dict(union="At least one day", overlap="Both days", both="Both answers correct")[k]
        )
        a, b = [rain("gp", g, k, pol=pol) * 100 for g in ("mixed", "shared")]
        report(6, row, title, "Four books", "percent", 81001, a, 2)
        report(6, row, title, "Eight books", "percent", 81001, b, 2)
        diff(6, row, title, "Eight minus four", "points", 81001, b - a, 2)
    for row, (code, title) in enumerate(
        zip(
            ["shared", "mixed", "targets_shared", "hidden_shared", "text", "numbers"],
            ["Shared", "By book", "Picture targets", "Hidden at test", "Words alone", "Counts"],
        ),
        1,
    ):
        for k, hd in zip(
            ("union", "increase", "decrease", "direction", "overlap"),
            ("Union", "More", "Fewer", "Order", "Overlap"),
        ):
            report(14, row, title, hd, "percent", 81001, rain("gp", code, k) * 100, 2)
    panels = [
        ("new", 101001, "retained", "Supplementary / Original"),
        ("new", 101001, "reset", "Supplementary / Original, reset"),
        ("new", 101001, "new", "Supplementary / Outside, reset"),
        ("edge", 111001, "anchor", "Retained / Fixed origin"),
        ("edge", 111001, "moving", "Retained / Moving piece only"),
        ("edge", 111001, "circle", "Retained / Loop"),
        ("cross", 111001, "anchor_same", "Reset / Fixed, original"),
        ("cross", 111001, "anchor_new", "Reset / Fixed, outside"),
        ("cross", 111001, "circle_same", "Reset / Loop, original"),
        ("cross", 111001, "circle_new", "Reset / Loop, outside"),
    ]
    for row, (d, seed, panel, title) in enumerate(panels, 1):
        for k, hd in zip(book_codes, book_names):
            report(15, row, title, hd, "percent", seed, rain(d, k, "union", p=panel) * 100, 2)
        for k, unit, mult, places in [("union", "points", 100, 2), ("logp", "nats", 1, 3)]:
            v = (rain(d, "shared", k, p=panel) - rain(d, "mixed", k, p=panel)) * mult
            diff(15, row, title, "Shared minus By book", unit, seed, v, places)

    assert len(pub) == 375
    header = [
        "table",
        "row",
        "label",
        "measure",
        "unit",
        "first_seed",
        "mean",
        "lower_95",
        "upper_95",
    ] + [f"run_{j + 1:02d}" for j in range(runs)]
    return [header] + sorted(pub, key=lambda row: (row[0], row[1]))


def boxes(root, sample):
    """Table 16 and the input-scale check, preserving independent seeds and families."""
    rows = [
        [
            "boxes",
            "table_row",
            "condition",
            "seed",
            "exchanges",
            "other_events",
            "accuracy_percent",
            "score_nats",
        ]
    ]
    titles = [
        "Words alone",
        "Reveal target",
        "Reveal and pictures",
        "Reveal and descriptions",
        "Requested position target",
        "Reveal and pictures (quarter scale)",
        "Reveal and descriptions (quarter scale)",
    ]
    for count, first_seed, modulus, arms in [
        (
            2,
            101,
            8,
            ["text", "target", "both", "describe", "side", "quarter_both", "quarter_describe"],
        ),
        (3, 301, 6, ["words", "target", "pictures", "descriptions", "side"]),
    ]:
        n = 1 if sample else (16 if count == 2 else 8)
        grid = [[i, j] for i, j in product(range(modulus), repeat=2) if (i - j) % modulus in (2, 5)]
        for row, arm in enumerate(arms, 1):
            for seed in range(first_seed, first_seed + n):
                if count == 2:
                    if arm == "side":
                        name = f"control_{seed}_side.json"
                    elif arm.startswith("quarter_"):
                        name = f"quarter_test_{seed}_{arm[8:]}.json"
                    else:
                        name = f"main_test_{seed}_{arm}.json"
                    data = json.loads((root / "box-pilot" / "runs" / name).read_text())
                    scores = data["checkpoints"]["2048"]
                else:
                    name = f"{seed}_{arm}.json"
                    data = json.loads((root / "box-pilot" / "three" / "runs" / name).read_text())
                    scores = data["metrics"]
                assert data["seed"] == seed and data["grid"] == grid
                assert len(grid) == len(scores["score"]) == len(scores["accuracy"])
                for j, (exchanges, other) in enumerate(grid):
                    acc = float(scores["accuracy"][j])
                    score = float(scores["score"][j])
                    assert 0 <= acc <= 1 and np.isfinite(score) and score <= 0
                    rows.append(
                        [
                            count,
                            row if row < 6 else "",
                            titles[row - 1],
                            seed,
                            exchanges,
                            other,
                            100 * acc,
                            score,
                        ]
                    )
    return rows
