"""Independent token interpreter. No calls to the compiler's update function."""

import numpy as np
from data import WORDS, SHAPE, C, M, T, frame_table


def replay(ep):
    # Decode from words alone. List operations use actual elements.
    for words, frames in zip(ep.words.tolist(), ep.states.tolist()):
        a, b = words[0][:2]
        x, y = a - 1, b - 1
        assert [x, y] == frames[0] and 0 <= x <= M and 0 <= y <= M
        lists = [list(range(x)), list(range(100, 100 + y))]
        for t, (left, right, verb, side, k, other, j) in enumerate(words):
            assert t == 0 or (left, right) == (0, 0)
            op, side, other = WORDS[verb], WORDS[side], WORDS[other]
            k, j = k - 1, j - 1
            if op in ("move", "copy"):
                assert k in (1, 2) and side in ("from-A", "from-B")
                src = int(side == "from-B")
                assert len(lists[src]) >= k
                items = lists[src][-k:]
                lists[1 - src].extend(items)
                if op == "move":
                    del lists[src][-k:]
                x, y = map(len, lists)
            elif op in ("change", "adjust-levels"):
                assert other in ("plus", "minus", "intake", "drain") and side in (
                    "plus",
                    "minus",
                    "intake",
                    "drain",
                )
                x += k if side in ("plus", "intake") else -k
                y += j if other in ("plus", "intake") else -j
            elif op in ("regroup", "pump", "augment", "refill"):
                assert side in ("to-port", "to-starboard", "into-first", "into-second")
                if op in ("pump", "refill"):
                    assert other in ("fast", "slow")
                    if other == "fast":
                        k *= 2
                for _ in range(k):
                    take = int(op in ("pump", "regroup"))
                    if side in ("to-port", "into-first"):
                        x, y = x + 1, y - take
                    else:
                        x, y = x - take, y + 1
            else:
                raise ValueError(op)
            assert [x, y] == frames[t + 1] and 0 <= x <= M and 0 <= y <= M


def check_frames(style):
    table = frame_table(style).reshape(2, C, C, *SHAPE)
    assert set(np.unique(table)) == {0, 1}
    if style:
        table = table[:, :, :, ::-1]
    for x in range(C):
        for y in range(C):
            a, b = table[0, x, y]
            assert np.array_equal(a.sum(0), 3 * (np.arange(20) < x))
            assert np.array_equal(b.sum(0), 3 * ((np.arange(20) >= x) & (np.arange(20) < x + y)))
            a, b = table[1, x, y]
            assert np.array_equal(a.sum(1), 3 * (np.arange(10) >= 10 - x))
            assert np.array_equal(b.sum(1), 3 * (np.arange(10) >= 10 - y))


def validate(src, train, test, style):
    from data import W
    from source import BOOKS, PER_BOOK, novelty

    check_frames(style)
    for ep in (src, train, test):
        replay(ep)
        assert np.min(ep.words) >= 0 and np.max(ep.words) < len(WORDS)
        assert np.all(ep.words[:, 1:, :2] == 0)
    assert len(train) == 256 and len(test) == 2048 and len(src) == 8192
    assert train.seen.mean() == 0.75 and test.seen.all()
    assert np.array_equal(train.seen[::2], train.seen[1::2])
    assert np.all(train.words[::2, :, 2] == W["move"]) and np.all(
        train.words[1::2, :, 2] == W["copy"]
    )
    assert np.all((train.words[::2] != train.words[1::2]).sum(axis=(1, 2)) == T)
    assert np.all(test.words[:, 0, 2] != test.words[:, 1, 2])
    assert np.sum(test.words[::8, 0, 2] == W["move"]) == 128
    assert len(np.unique(test.words[:, :2].reshape(len(test), -1), axis=0)) == 256
    assert len(np.unique(test.words.reshape(len(test), -1), axis=0)) == len(test)
    assert np.all(test.words[::2, -1, 2] == W["move"]) and np.all(
        test.words[1::2, -1, 2] == W["copy"]
    )
    assert np.all((test.words[::2] != test.words[1::2]).sum(axis=(1, 2)) == 1)
    assert np.array_equal(test.states[::2, :-1], test.states[1::2, :-1])
    delta = test.states[1::2, -1] - test.states[::2, -1]
    assert np.all((delta != 0).sum(axis=1) == 1)
    assert np.all(delta.sum(axis=1) == test.words[::2, -1, 4] - 1)
    for ed in (0, 1):
        ids = test.frame_ids(ed)
        assert np.array_equal(ids[::2, :-1], ids[1::2, :-1])
        assert (ids[::2, -1] != ids[1::2, -1]).all()
    assert not np.isin(src.words, [W["move"], W["copy"], W["from-A"], W["from-B"]]).any()
    assert np.array_equal(src.states[::2], src.states[1::2])
    assert np.array_equal(src.states[::4, 0], src.states[2::4, 0])
    assert np.all((src.words[::4] != src.words[2::4]).sum(axis=(1, 2)) == T)
    assert np.all(src.words[::4, :, 2] == W["pump" if style else "regroup"])
    assert np.all(src.words[2::4, :, 2] == W["refill" if style else "augment"])
    assert np.all(src.words[1::2, :, 2] == W["adjust-levels" if style else "change"])
    totals = src.states.sum(-1)
    assert np.all(np.diff(totals[src.kind == 0], axis=1) == 0)
    assert np.all(np.diff(totals[src.kind == 1], axis=1) > 0)
    assert np.all(src.seen.reshape(-1, 4) == src.seen[::4, None])
    assert len(src.random_map) == 8 and src.random_map.sum() == 4
    for b in range(BOOKS):
        mask = src.book == b
        x = src.words[mask][::4].reshape(PER_BOOK, -1)
        assert len(np.unique(x, axis=0)) == PER_BOOK
        assert src.seen[mask].sum() == 768
    # In B, pair each visible named trajectory with its identical explicit twin.
    # Check every full movie for every edition, even in the hidden stratum.
    fixed = src.edition("fixed")
    ref = src.states[::2, :, 0] * C + src.states[::2, :, 1]
    for e in range(5):
        ids = fixed.frame_ids(e).reshape(-1, 2, T + 1)
        assert np.array_equal(ids.min(1), ref) and np.array_equal(ids.max(1), ref + C * C)
        named = fixed.notation(e)[::2]
        assert np.all((named[::2] != named[1::2]) == (e >= 3))
        assert np.all(named[::2] == (src.random_map[src.book[::4]] if e == 2 else e % 3))
    for k in ("whole", "mix", "rule", "exception"):
        x = src.edition(k)
        assert x.seen.mean() == (0.75 if k == "whole" else 0.5)
        for e in (0, 1, 2):
            assert np.all(x.notation(e) == (src.random_map[src.book] if e == 2 else e))
        if k != "whole":
            assert np.all(x.seen.reshape(-1, 4).sum(1) == 2)
            assert np.array_equal(x.seen[::2], x.seen[1::2])
        for b in range(BOOKS):
            mask = x.seen & (x.book == b)
            assert x.kind[mask].mean() == {"rule": 0, "mix": 0.5, "exception": 1, "whole": 0.5}[k]
    new = novelty(train, test)
    assert new.any() and (~new).any() and (new[::2] & new[1::2]).any()
    return dict(
        transitions=int(sum(len(ep) * T for ep in (src, train, test))),
        book_map=src.random_map.tolist(),
        n_new=int(new.sum()),
        n_both_new=int((new[::2] & new[1::2]).sum()),
        validated=True,
    )
