"""Independent interpretation of the two command languages and drawing checks."""

from collections import Counter
import numpy as np
from lessons import W, N, WIDTH, bank, ids, SHAPE


def replay(ep):
    words = ep.words
    assert (words[:, 1:, 1:4] == 0).all()
    position = words[:, 0, 1:4].copy() - 1
    geom = ep.domain == "g"
    if geom:
        a, b, d = position.T
        assert np.all(words[:, :, 0] == W["pieces"])
    else:
        both, b, a = position.T
        assert np.all(words[:, :, 0] == W["weekends"])
        prob = np.stack([both, a - both, b - both, N - a - b + both], axis=1)
    states = []
    correct = []
    line = np.arange(N)[None, :]
    for step in range(4):
        if step:
            verb = words[:, step - 1, 4]
            q = words[:, step - 1, 5] - 1
            assert np.isin(q, [1, 2]).all()
            if geom:
                assert np.isin(verb, [W["toward-origin"], W["away-from-origin"]]).all()
                d = d + np.where(verb == W["toward-origin"], -q, q)
            else:
                assert np.isin(verb, [W["more-both"], W["fewer-both"]]).all()
                sign = np.where(verb == W["more-both"], 1, -1)
                prob = prob + (q * sign)[:, None] * np.array([[1, -1, -1, 1]])
        if geom:
            assert (d >= 0).all() and (d + b <= N).all()
            first = line < a[:, None]
            second = (line >= d[:, None]) & (line < (d + b)[:, None])
            assert (first.sum(1) == a).all() and (second.sum(1) == b).all()
            union = (first | second).sum(1)
            k = (first & second).sum(1)
        else:
            assert (prob >= 0).all() and (prob.sum(1) == N).all()
            assert (prob[:, 0] + prob[:, 1] == a).all()
            assert (prob[:, 0] + prob[:, 2] == b).all()
            union = prob[:, :3].sum(1)
            k = prob[:, 0]
        if step:
            correct.append(np.column_stack([union, k]))
        states.append(np.column_stack([a, b, k]))
    states = np.stack(states, axis=1)
    correct = np.stack(correct, axis=1)
    assert np.array_equal(states[:, :, 2], ep.rows[:, 2:])
    assert np.array_equal(states[:, 0, :2], ep.rows[:, :2])
    assert np.array_equal(correct, ep.y)
    return states, correct


def audit_bank():
    universe = bank().reshape(2, (N + 1) ** 3, *SHAPE)
    assert np.array_equal(universe[0].swapaxes(-1, -2), universe[1])
    legal = 0
    for a in WIDTH:
        for b in WIDTH:
            for k in range(max(a + b - N, 0), min(a, b) + 1):
                key = (a * (N + 1) + b) * (N + 1) + k
                opposite = (a * (N + 1) + N - b) * (N + 1) + a - k
                for ax in [0, 1]:
                    p, q = universe[ax, key].astype(bool)
                    r, s = universe[ax, opposite].astype(bool)
                    assert np.array_equal(r, p)
                    assert (p.sum(), q.sum(), (p & q).sum(), (p | q).sum()) == (
                        N * a,
                        N * b,
                        N * k,
                        N * (a + b - k),
                    )
                    assert (s.sum(), (r & s).sum(), (r & ~s).sum()) == (
                        N * (N - b),
                        N * (a - k),
                        N * k,
                    )
                    for i in [p, q, r, s]:
                        assert (np.diff(i.astype(int), axis=ax) == 0).all()
                        line = i[0, :] if ax == 0 else i[:, 0]
                        assert np.count_nonzero(np.diff(np.r_[0, line, 0])) == 2
                legal += 1
    return legal


def check(src, tr, ev, new, edges):
    for episode in (src, tr, ev):
        replay(episode)
    assert (
        len(set(map(tuple, np.concatenate([ep.rows for ep in (src, tr, ev)])))) == 6144 + 256 + 2592
    )
    assert not set(map(tuple, ev.rows[:, :-1])).intersection(
        set(map(tuple, np.concatenate([src.rows, tr.rows])[:, :-1]))
    )
    assert set(src.mix) == {0, 1} and src.mix.sum() == 4
    assert len(set(edges)) == 5 and len(set(sum([list(e) for e in edges], []))) == 5
    held = set()
    for a, b in edges:
        for x in (a, N - a):
            for y in (b, N - b):
                held |= {(x, y), (y, x)}
    assert len(held) == 32 and sum(new) == 1024
    assert held == set(map(tuple, ev.rows[new, :2]))
    assert len(set(map(tuple, ev.rows[~new, :2]))) == 49
    assert set(Counter(map(tuple, ev.rows[:, :2])).values()) == {32}
    assert (
        ev.rows[::4, :-1, None] == ev.rows.reshape(-1, 4, 6)[:, :, :-1].transpose(0, 2, 1)
    ).all()
    assert np.all(ev.rows[:, -1].reshape(-1, 4) - ev.rows[::4, -2, None] == [1, -1, 2, -2])
    assert (ev.words[::2, :, :4] == ev.words[1::2, :, :4]).all()
    assert (ev.words[::2, :2] == ev.words[1::2, :2]).all()
    assert (ev.y[::2, -1, 0] < ev.y[1::2, -1, 0]).all()
    assert (ev.y[::2, -1, 1] > ev.y[1::2, -1, 1]).all()
    support = {}
    for ep, label in [(src, "source"), (tr, "target")]:
        assert np.all(ep.seen[::2] == ep.seen[1::2])
        assert np.all(ep.book[::2] == ep.book[1::2])
        assert not held.intersection(map(tuple, ep.rows[:, :2]))
        assert ep.seen.mean() == 0.75
        for book in np.unique(ep.book):
            assert ep.seen[ep.book == book].mean() == 0.75
        assert set(ep.rows[:, 0]) == set(WIDTH) and set(ep.rows[:, 1]) == set(WIDTH)
        # Equality of full movies by partner, including their order of frames.
        assert np.array_equal(ids(ep.rows, 1)[::2], ids(ep.rows)[1::2])
        assert np.array_equal(ids(ep.rows)[::2], ids(ep.rows, 1)[1::2])
        for h in [0, 1, 2]:
            assert np.array_equal(ep.images(h, 1)[::2], ep.images(h)[1::2])
        testkey = ids(ev.rows[new]).ravel()
        assert not np.isin(testkey, ids(ep.rows)).any()
        assert not np.isin(testkey, ids(ep.rows, 1)).any()
        y = ep.y
        cross = ev.y[new, -1, :]
        support[label + "_union"] = int(np.isin(cross[:, 0], y[:, :, 0]).sum())
        support[label + "_answer_pair"] = int(
            np.isin(cross[:, 0] * 17 + cross[:, 1], y[:, :, 0] * 17 + y[:, :, 1]).sum()
        )
        support[label + "_pairs"] = len(set(map(tuple, ep.rows[:, :2])))
    return dict(validation=True, steps=sum(len(e) * 3 for e in [src, tr, ev]), **support)
