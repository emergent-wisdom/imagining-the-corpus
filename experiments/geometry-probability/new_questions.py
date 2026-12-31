"""Prespecified supplementary control with different source questions."""

import copy
import json
import time
import platform
import torch
import numpy as np
from run import digest, leak_tests
from learner import initialize, fit, Inputs, save_scores
from lessons import Episodes, lessons, N
from audit import check

START = 101001


class Exposed(Episodes):
    @property
    def y(self):
        return self.rows[:, None, :2] - self.rows[:, 3:, None]


def different(src):
    z = Exposed(src.rows, src.domain, src.seen, src.book, src.mix, src.words)
    assert src.domain == "g"
    a, b, start = src.words[:, 0, 1:4].T - 1
    # Compute exposed areas by occupying individual cells after each command.
    p = np.arange(N)[None, :]
    first = p < a[:, None]
    from lessons import W

    for t in range(3):
        q = src.words[:, t, 5] - 1
        start = start + np.where(src.words[:, t, 4] == W["toward-origin"], -q, q)
        second = (p >= start[:, None]) & (p < start[:, None] + b[:, None])
        assert np.array_equal((first & ~second).sum(1), z.y[:, t, 0])
        assert np.array_equal((second & ~first).sum(1), z.y[:, t, 1])
    return z


def carry(pre, base, fresh, mode):
    if mode == "retained":
        return copy.deepcopy(pre)
    z = copy.deepcopy(pre if mode in ("reset", "new") else base)
    if mode == "eye":
        z.eye.load_state_dict(pre.eye.state_dict())
    z.words.load_state_dict(fresh.words.state_dict())
    z.answer.load_state_dict(fresh.answer.state_dict())
    for name, p in z.state_dict().items():
        if name.split(".")[0] in ("words", "answer"):
            match = fresh
        elif mode == "eye" and name.startswith("eye."):
            match = pre
        elif mode in ("eye", "scratch"):
            match = base
        else:
            match = pre
        assert torch.equal(p, match.state_dict()[name])
    return z


def variants():
    for src_questions, transfers in [
        ("ordinary", ["retained", "reset"]),
        ("exposed", ["new", "eye"]),
    ]:
        for ax, neg, policy in [
            (0, 0, "full"),
            (1, 0, "full"),
            (2, 0, "full"),
            (0, 1, "full"),
            (1, 1, "full"),
            (0, 0, "text"),
        ]:
            yield (
                src_questions,
                ax,
                neg,
                policy,
                transfers if policy == "full" else [u for u in transfers if u != "eye"],
            )
    yield "none", 0, 0, "none", ["scratch"]


def trial(seed, outdir):
    t0 = time.monotonic()
    src, tr, ev, hold, edges = lessons("gp", seed)
    validation = check(src, tr, ev, hold, edges)
    alt = different(src)
    initial = initialize(seed)
    fresh = initialize(seed + 200000)
    held = Episodes(ev.rows[hold], ev.domain, ev.seen[hold], ev.book[hold], ev.mix, ev.words[hold])
    assert len(held) == 1024
    leak_tests(initial, held)
    inputs = [Inputs(held, a, 0, "full") for a in range(2)]
    last = torch.from_numpy(held.y[:, -1].copy())
    raw = {
        "test_words": held.words.astype(np.uint8),
        "test_states": held.rows.astype(np.uint8),
        "test_answers": held.y.astype(np.uint8),
        "unseen": np.ones(len(held), bool),
    }
    meta = dict(
        direction="new",
        seed=seed,
        params=sum(p.numel() for p in initial.parameters()),
        edges=edges,
        mixed_books=src.mix.tolist(),
        checks=validation,
        losses={},
        runs=[],
        torch=torch.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        machine=platform.machine(),
    )
    for questions, sa, sn, sm, transfers in variants():
        prep = copy.deepcopy(initial)
        name = f"{questions}_{sm}{sa}{sn}"
        if sm != "none":
            ep = alt if questions == "exposed" else src
            meta["losses"][name] = fit(prep, ep, sa, sn, sm, seed, "source")
        for transfer in transfers:
            for ta in (0, 1):
                key = f"{transfer}_{sm}{sa}{sn}_{ta}"
                net = carry(prep, initial, fresh, transfer)
                meta["losses"][key] = fit(net, tr, ta, 0, "full", seed, "target")
                save_scores(net, inputs[ta], last, raw, key)
                meta["runs"].append(
                    dict(
                        key=key,
                        source=sm,
                        source_axis=sa,
                        source_neg=sn,
                        target="full",
                        target_axis=ta,
                        target_neg=0,
                        mode="full",
                        epoch=8,
                        questions=questions,
                        transfer=transfer,
                    )
                )
    assert len(meta["runs"]) == 48 and len(meta["losses"]) == 60 and len(raw) == 100
    stem = outdir / f"new-{seed}"
    temp = stem.with_suffix(".partial.npz")
    np.savez_compressed(temp, **raw)
    temp.replace(stem.with_suffix(".npz"))
    meta["raw_sha256"] = digest(stem.with_suffix(".npz"))
    meta["seconds"] = time.monotonic() - t0
    temp = stem.with_suffix(".partial.json")
    temp.write_text(json.dumps(meta, indent=2, allow_nan=False))
    temp.replace(stem.with_suffix(".json"))
    print("new", seed, "complete", round(meta["seconds"], 1), "seconds", flush=True)
