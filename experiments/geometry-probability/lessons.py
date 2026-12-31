"""Paired geometry and probability lessons. No learner or numeric shortcuts in renderer."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import numpy as np

N = 16
WIDTH = range(4, 13)
STEPS = (-2, -1, 1, 2)
ENDS = (1, -1, 2, -2)
SEEDS = {"gp": 81001, "pg": 91001}
TRIALS = 32
SLOTS = 6
SHAPE = (2, N, N)
PIXELS = 2 * N * N
WORDS = (
    ("_",)
    + tuple(str(i) for i in range(N + 1))
    + ("pieces", "weekends", "toward-origin", "away-from-origin", "more-both", "fewer-both")
)
W = {w: i for i, w in enumerate(WORDS)}


def rng(seed, tag):
    return np.random.default_rng(np.random.SeedSequence([seed, tag]))


def size(w):
    return min(w, N - w)


def reduced(a, b):
    return tuple(sorted((size(a), size(b))))


def partner(row):
    a, b, *k = row
    return (a, N - b, *(a - i for i in k))


def canon(row):
    return min(row, partner(row))


def hold_edges(seed):
    q = rng(seed, 1).permutation(np.arange(4, 9)).tolist()
    return sorted(tuple(sorted(t)) for t in zip(q, q[1:] + q[:1]))


@lru_cache(maxsize=1)
def candidates():
    paths, test = [], {}
    for a, b in product(WIDTH, repeat=2):
        lo, hi = max(0, a + b - N), min(a, b)
        prefixes = []
        for k, x, y in product(range(lo, hi + 1), STEPS, STEPS):
            r, s = k + x, k + x + y
            if not (lo <= r <= hi and lo <= s <= hi):
                continue
            prefix = (a, b, k, r, s)
            if lo + 2 <= s <= hi - 2 and prefix < partner(prefix):
                prefixes.append(prefix)
            for z in STEPS:
                path = (*prefix, s + z)
                if lo <= s + z <= hi and path < partner(path):
                    paths.append(path)
        if b <= 8:
            test[a, b] = prefixes
    assert len(paths) == 7580 and len(test) == 45
    return paths, test


def sample(seed):
    """Make partner pairs first. Consecutive rows stay together only for masks."""
    paths, test = candidates()
    random = rng(seed, 2)
    reserved = set()
    trials = []
    for (a, b), choices in test.items():
        for i in random.choice(len(choices), 4 if b == 8 else 8, replace=False):
            u = choices[int(i)]
            for p in (u, partner(u)):
                assert p not in reserved
                reserved.add(p)
                trials.extend([(*p, p[-1] + inc) for inc in ENDS])
    assert len(reserved) == 648 and len(trials) == 2592
    edges = hold_edges(seed)

    def held(row):
        return reduced(*row[:2]) in edges

    pool = [p for p in paths if not held(p) and p[:-1] not in reserved]
    assert len(pool) >= 3200
    chosen = rng(seed, 3).choice(len(pool), 3200, replace=False)
    train = np.asarray([u for i in chosen for u in (pool[i], partner(pool[i]))], dtype=np.int64)
    new = np.asarray([held(r) for r in trials])
    assert new.sum() == 1024
    return train[:6144], train[6144:], np.asarray(trials, dtype=np.int64), new, edges


def encode(rows, domain):
    a, b = rows[:, 0], rows[:, 1]
    k = rows[:, 2:]
    delta = np.diff(k, axis=1)
    words = np.zeros((len(rows), 3, SLOTS), dtype=np.int64)
    if domain == "g":
        words[:, :, 0] = W["pieces"]
        words[:, 0, 1:4] = np.column_stack([a, b, a - k[:, 0]]) + 1
        words[:, :, 4] = np.where(delta > 0, W["toward-origin"], W["away-from-origin"])
    else:
        assert domain == "p"
        words[:, :, 0] = W["weekends"]
        words[:, 0, 1:4] = np.column_stack([k[:, 0], b, a]) + 1
        words[:, :, 4] = np.where(delta > 0, W["more-both"], W["fewer-both"])
    words[:, :, 5] = np.abs(delta) + 1
    return words


def answers(rows):
    a, b = rows[:, :2].T
    k = rows[:, 3:]
    return np.stack([a[:, None] + b[:, None] - k, k], axis=2)


def ids(rows, negative=0):
    a, b = rows[:, :2].T
    k = rows[:, 2:]
    if negative:
        b = N - b
        k = a[:, None] - k
    return (a * (N + 1) + b)[:, None] * (N + 1) + k


@lru_cache(maxsize=1)
def bank():
    """Unlabelled overlay of two bands. Only legal indices are ever looked up."""
    x = np.arange((N + 1) ** 3)
    a, b, k = x // (N + 1) ** 2, (x // (N + 1)) % (N + 1), x % (N + 1)
    p = np.arange(N)[None, :]
    d = (a - k)[:, None]
    lines = np.stack([p < a[:, None], (p >= d) & (p < d + b[:, None])], axis=1)
    r = np.broadcast_to(lines[:, :, None, :], (len(x), *SHAPE))
    return np.ascontiguousarray(
        np.stack([r, r.swapaxes(-1, -2)], axis=0).reshape(-1, PIXELS), dtype=np.uint8
    )


def raster_ids(rows, axes, negative=0):
    return ids(rows, negative) + np.asarray(axes).reshape(-1, 1) * (N + 1) ** 3


@dataclass
class Episodes:
    rows: np.ndarray
    domain: str
    seen: np.ndarray
    book: np.ndarray
    mix: np.ndarray
    words: np.ndarray

    def __len__(self):
        return len(self.rows)

    @property
    def y(self):
        return answers(self.rows)

    def images(self, layout, negative=0):
        axes = self.mix[self.book] if layout == 2 else layout
        return raster_ids(self.rows, axes, negative)

    def describe(self, i):
        return [" ".join(WORDS[j] for j in w if j) for w in self.words[i]]


def lessons(direction, seed):
    assert direction in SEEDS
    src, tr, ev, new, edges = sample(seed)
    mix = rng(seed, 4).permutation(np.arange(8) % 2)

    def pack(rows, d, books, all_visible=False):
        pair = np.arange(len(rows)) // 2
        book = np.arange(len(rows)) * books // len(rows)
        vis = (pair % 4 != 0) if not all_visible else np.ones(len(rows), bool)
        # Freeze the actual instructions before constructing any target or input.
        return Episodes(rows, d, vis, book, mix, encode(rows, d))

    return (
        pack(src, direction[0], 8),
        pack(tr, direction[1], 1),
        pack(ev, direction[1], 1, True),
        new,
        edges,
    )
