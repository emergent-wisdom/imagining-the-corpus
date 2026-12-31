"""Train one indexed block of a study. Called by reproduce.py in a fresh directory."""

import json
import sys
from pathlib import Path
from unittest.mock import patch


def folder(name):
    p = Path(name)
    p.mkdir(parents=True, exist_ok=True)
    return p


def initial(i):
    import factorial
    import model
    import numeric
    import run

    model.setup()
    for domain in ("math", "water"):
        seed = run.S[domain] + i
        run.trial(domain, seed, folder("results"))
        numeric.one(domain, seed, folder("numeric") / f"{domain}-{seed}.csv")
    factorial.trial(31001 + i, folder("followup"))


def exceptions(i):
    import model
    import run
    import run_allocation
    import run_held_allocation
    import run_holdout
    from source import STARTS
    from holdout import HELD_STARTS

    model.setup()
    for domain in ("math", "water"):
        standard = STARTS[domain] + i
        held = HELD_STARTS[domain] + i
        run.trial(domain, standard, folder("study"))
        run_allocation.trial(domain, standard, folder("allocation"))
        run_holdout.trial(domain, held, folder("holdout"))
        run_held_allocation.trial(domain, held, folder("held-allocation"))


def rain(i):
    import audit
    import audit_101021
    import cross
    import edge
    import learner
    import new_questions
    import run
    from edge_render import validate_bank
    from lessons import SEEDS

    learner.setup()
    audit.audit_bank()
    validate_bank()
    if i != "coverage":
        for direction in ("gp", "pg"):
            run.exercise(direction, SEEDS[direction] + i, folder("fits"))
        edge.trial(111001 + i, folder("edges"))
        cross.trial(111001 + i, folder("crossed"))
    seed = 101021 if i == "coverage" else 101001 + i
    # Keep the original draw. In this block only, one Saturday count is absent
    # in target training. Only the coverage assertion differs.
    if seed == 101021:
        with patch.object(new_questions, "check", audit_101021.check):
            new_questions.trial(seed, folder("questions"))
    else:
        new_questions.trial(seed, folder("questions"))


def boxes(i):
    import boxes as bank
    import pilot
    from side_probe import side_probe
    from three import runner

    runs = folder("runs")
    steps = [256, 512, 1024, 1536, 2048]
    seed = 101 + i
    train, test = bank.checks("train"), bank.checks("test")
    for arm in ("text", "target", "both", "describe"):
        pilot.train(train, test, seed, arm, steps, 0.004, 48, "test", "main", dump=True)
    side = side_probe(train, test, seed)
    (runs / f"control_{seed}_side.json").write_text(
        json.dumps(dict(seed=seed, kind="side", grid=test.grid, checkpoints=side), allow_nan=False)
    )
    bank.VB.mul_(0.25)
    bank.DB.mul_(0.25)
    train, test = bank.checks("train"), bank.checks("test")
    for arm in ("both", "describe"):
        pilot.train(
            train, test, seed, arm, steps, 0.004, 48, "test", "quarter", dump=True, scale=0.25
        )
    if i < 8:
        seed = 301 + i
        train, test = runner.data("train"), runner.data("test")
        assert train[3].isdisjoint(test[3])
        for arm in ("words", "target", "pictures", "descriptions", "side"):
            result = runner.fit(train, test, seed, arm)
            (folder("three/runs") / f"{seed}_{arm}.json").write_text(
                json.dumps(result, allow_nan=False)
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so the data checks are active.")
    group, index = sys.argv[1:]
    study = {
        "transfer-v1": initial,
        "transfer-v2": exceptions,
        "geometry-probability": rain,
        "box-pilot": boxes,
    }[group]
    sys.path.insert(0, str(Path(__file__).resolve().parent / group))
    if group == "geometry-probability" and index == "coverage":
        rain(index)
    else:
        index = int(index)
        assert 0 <= index < (16 if group == "box-pilot" else 32)
        study(index)
