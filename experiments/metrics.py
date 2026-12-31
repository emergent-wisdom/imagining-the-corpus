"""Recompute the reported metrics from generated predictions, grouped by seed."""

from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np


def paired_program(z, prefix, answer):
    """Mean joint log score, exact, move, copy, and both endings correct."""
    pred = z[prefix + "_pred"]
    lp = z[prefix + "_logp"].astype(float)
    assert pred.shape == lp.shape == answer.shape == (2048, 2)
    assert np.isfinite(lp).all() and (lp <= 0).all() and (pred <= 10).all()
    ok = np.all(pred == answer, axis=1).reshape(1024, 2)
    return [lp.sum() / 2048, ok.mean(), ok[:, 0].mean(), ok[:, 1].mean(), ok.all(axis=1).mean()]


def initial(root, n):
    """Tables 1, 2, 7–9. Source assignment is relative to each target drawing."""
    out = defaultdict(list)

    def mapping(g, t):
        return [t, 1 - t, 2][g]

    for domain, start in [("math", 11001), ("water", 21001)]:
        for seed in range(start, start + n):
            pattern = f"{domain}-{seed}.npz"
            with (
                np.load(root / "results" / pattern, allow_pickle=False) as main,
                np.load(root / "numeric" / pattern, allow_pickle=False) as numbers,
            ):
                gold = main["test_states"][:, -1]
                out[domain, "words"].append(paired_program(main, "text00_history", gold))
                for g, t in product(range(3), range(2)):
                    pair = f"{mapping(g, t)}{t}"
                    for label, key in [
                        ("full", f"full{pair}_history"),
                        ("target", f"target{pair}_history"),
                        ("last", f"full{pair}_last"),
                        ("words", f"full{pair}_words"),
                        ("numeric", f"numeric{pair}"),
                    ]:
                        z = numbers if label == "numeric" else main
                        out[domain, (label, g, t)].append(paired_program(z, key, gold))
    for seed in range(31001, 31001 + n):
        with np.load(root / "followup" / f"math-{seed}.npz", allow_pickle=False) as z:
            gold = z["test_states"][:, -1]
            for r, k, t in product(range(3), range(3), range(2)):
                key = f"joint{mapping(r, t)}{mapping(k, t)}{t}"
                out["check", (r, k, t)].append(paired_program(z, key, gold))
    return {k: np.array(rows) for k, rows in out.items()}


def exceptions(root, n):
    """Tables 3, 4, 10–13. Each seed has one result for each applicable drawing."""
    out = defaultdict(list)
    for held, domain in product((False, True), ("math", "water")):
        start = (41001 if domain == "math" else 51001) + 20000 * held
        parts = ("holdout", "held-allocation") if held else ("study", "allocation")
        for seed in range(start, start + n):
            for part in parts:
                file = root / part / f"{domain}-{seed}.npz"
                with np.load(file, allow_pickle=False) as z:
                    gold = z["test_states"][:, -1]
                    for name in z.files:
                        if not name.endswith("_pred"):
                            continue
                        key = name[:-5]
                        curriculum, ed, condition, drawing, mode = key.split("_")
                        ed, drawing = int(ed), int(drawing)
                        if curriculum == "allocation":
                            group = (
                                ("rule" if ed == drawing else "exception")
                                if ed < 2
                                else ("split", "paired")[ed - 2]
                            )
                        elif condition == "text":
                            group = "none"
                        elif ed < 2:
                            group = "shared" if ed == drawing else "switched"
                        elif ed == 2:
                            group = "book"
                        else:
                            group = "match_rule" if ed - 3 == drawing else "match_exception"
                        condition = "hidden" if mode == "words" else condition
                        index = held, domain, curriculum, condition, group, drawing
                        out[index].append(paired_program(z, key, gold))
    assert all(len(x) == n for x in out.values())

    def get(held, domain, curriculum, g="shared", c="full", t=None):
        def drawing(k):
            return np.array(out[held, domain, curriculum, c, g, k])

        if t is not None:
            return drawing(t)
        if c == "text":
            return drawing(0)
        return (drawing(0) + drawing(1)) / 2

    return get


def rain_label(entry):
    """Separate the target convention, source assignment, and test intervention."""
    source = entry["source"]
    if "view" in entry:
        panel = entry["view"]
        if "questions" in entry:
            panel += "_" + entry["questions"]
        return panel, "direct", {"none": "scratch", "text": "source_text"}.get(source, source)
    if source == "text":
        group = "text" if entry["target"] == "text" else "source_text"
    elif source in ("none", "numbers"):
        group = "scratch" if source == "none" else "numbers"
    else:
        axis = entry["source_axis"]
        group = "mixed" if axis == 2 else "shared" if axis == entry["target_axis"] else "rotated"
        if entry["source_neg"] != entry["target_neg"]:
            group = {"mixed": "opposite_mix", "shared": "opposite", "rotated": "opposite_rot"}[
                group
            ]
        if source == "targets":
            group = "targets_" + group
        elif entry["mode"] == "hidden":
            group = "hidden_" + group
        elif entry["epoch"] == 2:
            group = "early_" + group
    return entry.get("transfer", "standard"), "inverse" if entry["target_neg"] else "direct", group


def rain(root, n):
    """Tables 5, 6, 14 and 15. Average offsets within an axis and axes within a seed."""
    metrics = defaultdict(list)
    conditions = json.loads(Path(__file__).with_name("conditions.json").read_text())
    for d, folder, start in [
        ("gp", "fits", 81001),
        ("pg", "fits", 91001),
        ("new", "questions", 101001),
        ("edge", "edges", 111001),
        ("cross", "crossed", 111001),
    ]:
        for seed in range(start, start + n):
            file = root / folder / f"{d}-{seed}.npz"
            with np.load(file, allow_pickle=False) as z:
                states = z["test_states"].astype(int)
                keep = z["unseen"] if "unseen" in z.files else np.ones(len(states), bool)
                assert keep.sum() == 1024
                a, b, overlap = states[keep, 0], states[keep, 1], states[keep, -1]
                union = a + b - overlap
                assert np.array_equal(union, z["test_answers"][keep, -1, 0])
                assert np.array_equal(overlap, z["test_answers"][keep, -1, 1])
                assert (union[::2] < union[1::2]).all()
                keys = {key[:-5] for key in z.files if key.endswith("_pred")}
                assert keys == {entry["key"] for entry in conditions[d]}
                for entry in conditions[d]:
                    panel, polarity, group = rain_label(entry)
                    key = entry["key"]
                    pred = z[key + "_pred"].reshape(-1, len(keep), 2)[:, keep]
                    lp = z[key + "_logp"].astype(float).reshape(-1, len(keep), 2)[:, keep]
                    assert (pred <= 16).all() and np.isfinite(lp).all() and (lp <= 0).all()
                    yes = pred[:, :, 0] == union
                    both = pred[:, :, 1] == overlap
                    scores = dict(
                        union=yes.mean(),
                        overlap=both.mean(),
                        both=(yes & both).mean(),
                        paired=(yes[:, ::2] & yes[:, 1::2]).mean(),
                        increase=yes[:, ::2].mean(),
                        decrease=yes[:, 1::2].mean(),
                        direction=(pred[:, ::2, 0] < pred[:, 1::2, 0]).mean(),
                        logp=lp[:, :, 0].mean(),
                    )
                    for m, value in scores.items():
                        metrics[d, panel, polarity, group, m].append((seed, value))

    def values(d, group, measure, p="standard", pol="direct"):
        entries = metrics[d, p, pol, group, measure]
        assert len(entries) in (n, 2 * n) and len({s for s, _ in entries}) == n
        return np.array([v for _, v in sorted(entries)]).reshape(n, -1).mean(1)

    return values
