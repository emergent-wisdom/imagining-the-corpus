"""Follow-up. Cross operation wording with the range of visible changes."""

import csv
import json
import time
import copy
from itertools import product
import numpy as np
from data import source, pure_programs, mixed_programs, initial_words, stream, Episodes, W, ED, C
from audit import check, replay
from model import initialized, fit
from run import measure, novelty, S, group, leak_tests


def write(file, rows):
    with open(file, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


SEEDS = range(31001, 31033)


def explicit(p):
    w = initial_words(p)
    d = np.diff(p, axis=1)
    w[:, :, 2] = W["change"]
    for i in [0, 1]:
        a = d[:, :, i]
        assert np.all(np.isin(abs(a), [1, 2]))
        w[:, :, 3 + i * 2] = np.where(a > 0, W["plus"], W["minus"])
        w[:, :, 4 + i * 2] = abs(a) + 1
    return w


class Crossed(Episodes):
    def notation(self, edition):
        r, v = divmod(edition, 3)
        # Blocks 0 and 1 are twins. Block 3 varies and 2 conserves.
        first = self.random_map[0, self.book] if r == 2 else r
        second = self.random_map[1, self.book] if v == 2 else v
        return np.where(self.kind < 2, self.kind ^ first, (3 - self.kind) ^ second)


def make(seed):
    a = source(seed + 1000000, "math", 8, 256)
    b = source(seed, "math", 8, 256)
    n = 8 * 256
    ap = a.states[:n]
    bp = b.states[:n]
    assert np.array_equal(a.book, b.book) and np.array_equal(a.seen, b.seen)
    assert np.array_equal(explicit(b.states[n:]), b.words[n:])
    order = stream(seed, 27).permutation(np.arange(8) % 4)
    maps = np.stack((order // 2, order % 2))
    ep = Crossed(
        words=np.concatenate((a.words[:n], explicit(ap), explicit(bp), b.words[n:])),
        states=np.concatenate((ap, ap, b.states)),
        seen=np.tile(a.seen, 2),
        kind=np.repeat(np.arange(4), n),
        book=np.tile(a.book, 2),
        random_map=maps,
    )
    return ep, b


def audit(ep, other, train, test):
    check(other, train, test, 0)
    replay(ep)
    assert len(ep) == 8192 and np.all(ep.random_map.mean(1) == 0.5)
    assert np.all(np.bincount(ep.random_map[0] * 2 + ep.random_map[1]) == 2)
    assert np.all(np.diff(ep.states[ep.kind < 3].sum(-1), axis=1) == 0)
    varied = float(np.mean(np.diff(ep.states[ep.kind == 3].sum(-1), axis=1) != 0))
    assert 0 < varied < 1
    ctx = 2 * ep.book + ep.seen

    # Retain frame ID and book/mask for every complete sequence in this key.
    def movie(i):
        code = ctx.copy()
        for ids in ep.frame_ids(i).T:
            code = code * (2 * C * C) + ids
        return np.sort(code)

    facts = ep.frame_ids(0)
    ref = np.sort(ctx[:, None] * 2 * C * C + facts, axis=0)
    for r, v in product(range(3), range(3)):
        edition = 3 * r + v
        assert np.array_equal(movie(edition), movie(v))
        assert np.array_equal(
            ref, np.sort(ctx[:, None] * 2 * C * C + ep.frame_ids(edition), axis=0)
        )
        fmt = ep.notation(edition)
        for book in range(8):
            mask = ep.book == book
            assert np.array_equal(np.bincount(fmt[mask & ep.seen]), [384, 384])
            assert np.array_equal(np.bincount(fmt[mask & ~ep.seen]), [128, 128])
            for role, s in ((0, r), (3, v)):
                which = s if s != 2 else ep.random_map[int(role == 3), book]
                assert np.all(fmt[mask & (ep.kind == role)] == which)
                assert np.all(fmt[mask & (ep.kind == role ^ 1)] == 1 - which)
    return dict(vary_changed=varied, verified=True, book_maps=ep.random_map.tolist())


def trial(seed, folder):
    start = time.monotonic()
    out = folder / f"math-{seed}"
    src, other = make(seed)
    train, _ = pure_programs(seed, S["target_programs"], S["pure_control"])
    test = mixed_programs(seed, S["test_prefixes"])
    checks = audit(src, other, train, test)
    base = initialized(seed)
    leak_tests(base, test, 0)
    unseen = novelty(train, test)
    rows = []
    raw = {"test_words": test.words.astype(np.uint8), "test_states": test.states.astype(np.uint8)}
    for r, v in product(range(3), range(3)):
        pre = copy.deepcopy(base)
        fit(
            pre,
            src,
            3 * r + v,
            0,
            "full",
            seed,
            "source",
            S["source_epochs"],
            S["source_batch"],
            S["source_lr"],
        )
        for j in (0, 1):
            net = copy.deepcopy(pre)
            fit(
                net,
                train,
                j,
                0,
                "full",
                seed,
                "program",
                S["primary"],
                S["target_batch"],
                S["target_lr"],
            )
            val = measure(net, test, j, 0, "full", "history", unseen, raw, f"joint{r}{v}{j}")
            rows.append(
                dict(
                    seed=seed,
                    regroup=ED[r],
                    varied=ED[v],
                    target=ED[j],
                    R=group("full", r, j),
                    V=group("full", v, j),
                    **val,
                )
            )
    np.savez_compressed(out.with_suffix(".npz"), **raw)
    meta = dict(seed=seed, checks=checks)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    tmp = out.with_suffix(".csv.part")
    write(tmp, rows)
    tmp.replace(out.with_suffix(".csv"))
    print(
        seed,
        len(rows),
        "learners complete",
        round(time.monotonic() - start, 1),
        "seconds",
        flush=True,
    )
