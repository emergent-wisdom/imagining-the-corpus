"""Nonvisual current-state control with identical numerical and visual targets."""

import copy
import csv
import time
import numpy as np
import torch
from data import C, PIXELS, SHAPE, ED, source, pure_programs, mixed_programs
from model import initialized, fit, Batch
from run import group, measure, S, novelty


def table():
    # Indicator positions 0..10 for the first number and 11..21 for the second.
    x, y = torch.meshgrid(torch.arange(C), torch.arange(C), indexing="ij")
    words = torch.zeros((C, C, PIXELS))
    words[x, y, x] = 1.0
    words[x, y, C + y] = 1.0
    assert words.sum(-1).eq(2).all()
    return words


def adapter(style, words):
    # This hook receives the SAME past rasters as the history model.
    def convert(net, inputs):
        tokens, past, visible = inputs
        counts = past.view(*past.shape[:-1], *SHAPE).sum((-1, -2)).long() // 3
        coded = words[counts[:, :, style], counts[:, :, 1 - style]]
        return (tokens, coded, visible)

    return convert


def check_adapter(fn, ep, style):
    for ed in (0, 1):
        batch = Batch(ep, ed, style)
        inputs, y, v, mask = batch.tensors(slice(None), "full")
        tokens, coded, visible = fn(None, inputs)
        expected = torch.from_numpy(ep.states[:, :-1])
        assert torch.equal(coded[:, :, :C].argmax(-1), expected[:, :, 0])
        assert torch.equal(coded[:, :, C : 2 * C].argmax(-1), expected[:, :, 1])
        assert torch.equal(tokens, inputs[0]) and torch.equal(visible, mask)
        assert not coded[:, :, 2 * C :].any()
        assert coded.sum(-1).eq(2.0).all()


def one(domain, seed, out):
    t0 = time.monotonic()
    style = int(domain == "water")
    src = source(seed, domain, S["source_books"], S["transfers_per_book"])
    train, _ = pure_programs(seed, S["target_programs"], S["pure_control"])
    test = mixed_programs(seed, S["test_prefixes"])
    new = novelty(train, test)
    convert = adapter(style, table())
    for batch in (test, train, src):
        check_adapter(convert, batch, style)
    rows = []
    raw = {}
    for i in range(3):
        model = initialized(seed)
        model.register_forward_pre_hook(convert)
        fit(
            model,
            src,
            i,
            style,
            "full",
            seed,
            "source",
            S["source_epochs"],
            S["source_batch"],
            S["source_lr"],
        )
        for j in (0, 1):
            learner = copy.deepcopy(model)
            assert len(learner._forward_pre_hooks) == 1
            fit(
                learner,
                train,
                j,
                style,
                "full",
                seed,
                "program",
                S["primary"],
                S["target_batch"],
                S["target_lr"],
            )
            r = measure(learner, test, j, style, "full", "history", new, raw, f"numeric{i}{j}")
            rows.append(
                dict(
                    domain=domain,
                    seed=seed,
                    source=ED[i],
                    target=ED[j],
                    mapping=group("full", i, j),
                    **r,
                )
            )
    np.savez_compressed(out.with_suffix(".npz"), **raw)
    tmp = out.with_suffix(".csv.part")
    with tmp.open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)
    print(
        domain, seed, "checked and fitted", round(time.monotonic() - t0, 2), "seconds", flush=True
    )
