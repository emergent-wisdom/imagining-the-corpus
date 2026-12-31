"""Exploratory extension of the complete visibility check to withheld count pairs."""

import copy
import json
import platform
import time
import numpy as np
import torch
from run import measure, leak_tests
from model import initialized, fit
from source import novelty
from allocation import allocated, check, mapping, Allocation
from holdout import held_pairs, restricted_source, train_programs, test_programs, check_holdout


def trial(domain, seed, outdir):
    t0 = time.monotonic()
    style = int(domain == "water")
    held = held_pairs(seed)
    original = restricted_source(seed, domain, held)
    train = train_programs(seed, held)
    test = test_programs(seed, held)
    checks = check_holdout(original, train, test, style, held)
    # The independent balanced assignment coin uses only book and visibility.
    plan = allocated(seed, domain)
    assert np.array_equal(plan.book, original.book) and np.array_equal(plan.seen, original.seen)
    x = Allocation(
        original.words,
        original.states,
        original.seen,
        original.kind,
        original.book,
        original.random_map,
        original.explicit,
        plan.half,
    )
    del plan
    checks["allocation"] = check(x)
    base = initialized(seed)
    leak_tests(base, test, style)
    meta = dict(
        domain=domain,
        seed=seed,
        torch=torch.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        machine=platform.machine(),
        checks=checks,
        params=sum(v.numel() for v in base.parameters()),
        training={},
        runs=[],
    )
    raw = {
        "test_words": test.words.astype(np.uint8),
        "test_states": test.states.astype(np.uint8),
        "new_local": novelty(train, test),
    }
    for ed in range(4):
        pre = copy.deepcopy(base)
        name = f"allocation_{ed}_full"
        meta["training"][name] = fit(pre, x, ed, style, "full", seed, "source", 5, 128, 0.003)
        for t in (0, 1):
            m = copy.deepcopy(pre)
            job = f"{name}_{t}"
            meta["training"][job] = fit(m, train, t, style, "full", seed, "program", 8, 32, 0.0015)
            if ed == 0 and t == 0:
                leak_tests(m, test, style)
            key = job + "_history"
            measure(m, test, t, style, "full", "history", raw, key)
            meta["runs"].append(
                dict(
                    key=key,
                    curriculum="allocation",
                    source=ed,
                    condition="full",
                    target=t,
                    group=mapping(ed, t),
                    mode="history",
                )
            )
    assert len(meta["runs"]) == 8 and len(raw) == 19 and len(meta["training"]) == 12
    stem = outdir / f"{domain}-{seed}"
    np.savez_compressed(stem.with_suffix(".npz"), **raw)
    meta["seconds"] = time.monotonic() - t0
    with stem.with_suffix(".json").open("w") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
    print(domain, seed, "complete", round(meta["seconds"], 1), "seconds", flush=True)
