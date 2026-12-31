"""Deterministic CPU fits for the standard rule and exception experiment."""

import numpy as np
import torch
import json
import copy
import time
import platform
from data import pure_programs, mixed_programs
from model import initialized, fit, logits, Batch
from audit import validate
from source import source, assignments, group, novelty


@torch.no_grad()
def leak_tests(model, test, style):
    # The last verb must not affect earlier computations. Neither numerical
    # answers nor the raster after the final command may enter the input.
    for ed in (0, 1):
        inputs, _, _, _ = Batch(test, ed, style).tensors(slice(None), "full")
        out, image = model(*inputs)
        torch.testing.assert_close(out[::2, :-1], out[1::2, :-1], rtol=0, atol=0)
        torch.testing.assert_close(image[::2, :-1], image[1::2, :-1], rtol=0, atol=0)
        corrupted = copy.deepcopy(test)
        corrupted.states[:, -1] = 999
        torch.testing.assert_close(
            out[:, -1], logits(model, corrupted, ed, style, "full"), rtol=0, atol=0
        )
        a = logits(model, test, ed, style, "full", "words")
        z = logits(model, test, 1 - ed, style, "target", "history")
        torch.testing.assert_close(a, z, rtol=0, atol=0)


@torch.no_grad()
def measure(net, test, ted, style, cond, mode, raw, key):
    out = logits(net, test, ted, style, cond, mode)
    truth = torch.from_numpy(test.states[:, -1].copy())
    logpt = out.log_softmax(-1).gather(-1, truth[:, :, None]).squeeze(-1).numpy()
    assert np.isfinite(logpt).all()
    raw[key + "_logp"] = logpt
    raw[key + "_pred"] = out.argmax(-1).numpy().astype(np.uint8)


def trial(domain, seed, outdir):
    t0 = time.monotonic()
    style = int(domain == "water")
    src = source(seed, domain)
    train, _ = pure_programs(seed)
    test = mixed_programs(seed)
    checks = validate(src, train, test, style)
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
        pre = copy.deepcopy(base)
        name = f"{curriculum}_{ed}_{cond}"
        meta["training"][name] = fit(
            pre, src.edition(curriculum), ed, style, cond, seed, "source", 5, 128, 0.003
        )
        for target in (0,) if cond == "text" else (0, 1):
            m = copy.deepcopy(pre)
            job = f"{name}_{target}"
            meta["training"][job] = fit(
                m, train, target, style, cond, seed, "program", 8, 32, 0.0015
            )
            if job == "whole_0_full_0":
                leak_tests(m, test, style)
            for mode in ("history", "words") if cond == "full" else ("history",):
                key = f"{job}_{mode}"
                measure(m, test, target, style, cond, mode, raw, key)
                meta["runs"].append(
                    dict(
                        key=key,
                        curriculum=curriculum,
                        source=ed,
                        condition=cond,
                        target=target,
                        group=group(curriculum, ed, target) if cond != "text" else "none",
                        mode=mode,
                    )
                )
    assert len(meta["runs"]) == 81 and len(raw) == 165 and len(meta["training"]) == 71
    stem = outdir / f"{domain}-{seed}"
    np.savez_compressed(stem.with_suffix(".npz"), **raw)
    meta["seconds"] = time.monotonic() - t0
    with stem.with_suffix(".json").open("w") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
    print(domain, seed, "complete", round(meta["seconds"], 1), "seconds", flush=True)
