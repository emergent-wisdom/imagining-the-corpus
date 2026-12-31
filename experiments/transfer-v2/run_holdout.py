"""Train only the prospectively defined supplementary holdout comparisons."""

import copy
import json
import platform
import time
import numpy as np
import torch
from run import measure, leak_tests
from model import initialized, fit
from source import assignments, group, novelty
from holdout import held_pairs, restricted_source, train_programs, test_programs, check_holdout


def trial(domain, seed, outdir):
    t0 = time.monotonic()
    style = int(domain == "water")
    held = held_pairs(seed)
    src = restricted_source(seed, domain, held)
    train = train_programs(seed, held)
    test = test_programs(seed, held)
    checks = check_holdout(src, train, test, style, held)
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
    for curriculum, ed, cond in assignments():
        if ed >= 3 or cond != "full":
            continue
        pre = copy.deepcopy(base)
        name = f"{curriculum}_{ed}_{cond}"
        meta["training"][name] = fit(
            pre, src.edition(curriculum), ed, style, cond, seed, "source", 5, 128, 0.003
        )
        for target in (0, 1):
            m = copy.deepcopy(pre)
            job = f"{name}_{target}"
            meta["training"][job] = fit(
                m, train, target, style, cond, seed, "program", 8, 32, 0.0015
            )
            if job == "whole_0_full_0":
                leak_tests(m, test, style)
            key = f"{job}_history"
            measure(m, test, target, style, cond, "history", raw, key)
            meta["runs"].append(
                dict(
                    key=key,
                    curriculum=curriculum,
                    source=ed,
                    condition=cond,
                    target=target,
                    group=group(curriculum, ed, target),
                    mode="history",
                )
            )
    assert len(meta["runs"]) == 30 and len(raw) == 63 and len(meta["training"]) == 45
    stem = outdir / f"{domain}-{seed}"
    np.savez_compressed(stem.with_suffix(".npz"), **raw)
    meta["seconds"] = time.monotonic() - t0
    with stem.with_suffix(".json").open("w") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
    print(domain, seed, "complete", round(meta["seconds"], 1), "seconds", flush=True)
