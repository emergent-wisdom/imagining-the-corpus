"""Audit for the single original draw 101021. No change to data or learner.

The original assertion assumed that all nine counts would occur separately in
each column of each training subject. A random target sample need not do that.
In this exact draw a=4 is absent from target only. Require that precise support.
This function otherwise duplicates audit.check. Verify the one-line diff before
using it. All other blocks continue to use audit.check.
"""

from collections import Counter
import numpy as np
from audit import replay
from lessons import N, WIDTH, ids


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
        assert set(ep.rows[:, 0]) == (set(WIDTH) - ({4} if label == "target" else set())) and set(
            ep.rows[:, 1]
        ) == set(WIDTH)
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
