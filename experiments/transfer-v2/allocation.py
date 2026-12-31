"""Visible-case control with equal per-book exposure to each diagram."""

import numpy as np
from source import BOOKS, PER_BOOK, Source, source, stream
from data import C


class Allocation(Source):
    def notation(self, edition):
        assert edition in (0, 1, 2, 3)
        if edition in (0, 1):
            return self.kind ^ edition
        if edition == 2:
            return self.half ^ self.kind
        return self.half.copy()


def allocated(seed, d):
    src = source(seed, d)
    rng = stream(seed, 91)
    coin = np.zeros(BOOKS * PER_BOOK, dtype=np.int64)
    for book in range(BOOKS):
        for vis in (True, False):
            pick = (src.book[::4] == book) & (src.seen[::4] == vis)
            coin[pick] = rng.permutation(np.arange(int(pick.sum())) % 2)
    return Allocation(
        src.words,
        src.states,
        src.seen,
        src.kind,
        src.book,
        src.random_map,
        src.explicit,
        np.repeat(coin, 4),
    )


def mapping(ed, target):
    if ed < 2:
        return "rule" if ed == target else "exception"
    return ("split", "paired")[ed - 2]


def check(x):
    assert x.seen.mean() == 0.75
    assert np.all(x.seen.reshape(-1, 4) == x.seen[::4, None])
    assert np.all(x.states[::2] == x.states[1::2])
    for ed in range(4):
        labels = x.notation(ed)
        assert np.array_equal(
            x.frame_ids(ed) // (C * C), np.broadcast_to(labels[:, None], (len(x), 4))
        )
        assert np.all(labels[::2] == labels[1::2])
        assert np.all((labels[::4] == labels[2::4]) == (ed == 3))
        if ed < 2:
            assert np.all((labels == ed) == (x.kind == 0))
        else:
            assert np.all(labels[::4] == x.half[::4])
        for book in range(BOOKS):
            for vis in (True, False):
                mask = (x.book == book) & (x.seen == vis)
                n = 384 if vis else 128
                for diagram in (0, 1):
                    where = mask & (labels == diagram)
                    assert where.sum() == n
                    if ed >= 2:
                        assert x.kind[where].sum() == n // 2
                    if ed < 3:
                        assert np.all(where.reshape(-1, 4).sum(1)[mask[::4]] == 2)
    return True
