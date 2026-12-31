"""Four extra fits in each original block. Identical mask and per-book exposure."""

import copy
import json
import platform
import time
import numpy as np
import torch
from run import measure, leak_tests
from model import initialized, fit
from data import pure_programs, mixed_programs
from audit import validate
from source import source, novelty
from allocation import allocated, check, mapping


def trial(domain, seed, outdir):
    t0 = time.monotonic()
    style = int(domain == "water")
    x = allocated(seed, domain)
    original = source(seed, domain)
    train, _ = pure_programs(seed)
    test = mixed_programs(seed)
    checks = validate(original, train, test, style)
    for attr in ("words", "states", "seen", "kind", "book", "explicit"):
        assert np.array_equal(getattr(x, attr), getattr(original, attr))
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
