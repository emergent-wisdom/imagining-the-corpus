"""Generate matched, explicitly cued rule and exception examples."""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
import numpy as np
from data import Episodes, T, M, W, initial_words, stream

BOOKS, PER_BOOK = 8, 256
STARTS = {"math": 41001, "water": 51001}
TRIALS = 32


# Ordered choices for curriculum, source edition and supervision.
# Editions 0/1 specify the drawing for the named transfer. 2 varies by book.
# 3/4 reserve the other drawing for the named exception (B split controls).
def assignments():
    for curriculum in ("whole", "fixed", "mix", "rule", "exception"):
        for ed in range(5 if curriculum == "fixed" else 3):
            yield curriculum, ed, "full"
    for curriculum in ("whole", "fixed"):
        for ed in range(3):
            yield curriculum, ed, "target"
    yield "whole", 0, "text"


def group(curriculum, ed, target):
    if ed == 2:
        return "book"
    if ed >= 3:
        assert curriculum == "fixed"
        return "match_rule" if ed - 3 == target else "match_exception"
    return "shared" if ed == target else "switched"


@dataclass
class Source(Episodes):
    explicit: np.ndarray = None
    half: np.ndarray = None
    curriculum: str = "whole"

    def notation(self, edition):
        if edition == 2:
            main = self.random_map[self.book]
        else:
            assert edition in (0, 1, 3, 4)
            main = np.full(len(self), edition % 3, dtype=np.int64)
        if self.curriculum == "fixed":
            # Each trajectory is given twice, one reading per drawing.
            return main ^ self.explicit ^ (self.kind if edition >= 3 else 0)
        assert edition < 3
        return main

    def edition(self, curriculum):
        if curriculum in ("whole", "fixed"):
            return replace(self, curriculum=curriculum)
        selected = {"mix": self.half, "rule": 0, "exception": 1}[curriculum]
        return replace(self, curriculum=curriculum, seen=(self.kind == selected))


@lru_cache(maxsize=2)
def families(domain):
    assert domain in STARTS
    rates = (1, 2) if domain == "water" else (1,)
    commands = list(product((0, 1), (1, 2), rates))  # origin, duration or amount, rate
    initial = np.asarray(list(product(range(1, 9), repeat=2)))
    seq = np.asarray(list(product(commands, repeat=T)))
    n = len(initial) * len(seq)
    start = np.repeat(initial, len(seq), axis=0)
    actions = np.tile(seq, (len(initial), 1, 1))
    paths = np.empty((n, 2, T + 1, 2), dtype=np.int64)
    paths[:, :, 0] = start[:, None, :]
    valid = np.ones(n, dtype=bool)
    idx = np.arange(n)
    for t in range(T):
        origin, duration, rate = actions[:, t].T
        k = duration * rate
        # Both readings start from the same counts, then follow different paths.
        # Screen even the increase-only rows for enough units on the other side.
        prior = paths[:, :, t]
        valid &= (prior[idx, :, origin] >= k[:, None]).all(1)
        valid &= (prior[idx, :, 1 - origin] + k[:, None] <= M).all(1)
        paths[:, :, t + 1] = prior
        paths[idx, 0, t + 1, origin] -= k
        paths[idx, :, t + 1, 1 - origin] += k[:, None]
    return paths[valid], actions[valid]


def source(seed, domain):
    rng = stream(seed, 1)
    pool, instructions = families(domain)
    chosen = np.stack([rng.choice(len(pool), PER_BOOK, replace=False) for _ in range(BOOKS)])
    n = BOOKS * PER_BOOK
    # Row order within a family is transfer named, transfer restated,
    # increase named, increase restated. Training shuffles all rows each pass.
    trajectory = pool[chosen.ravel()].reshape(2 * n, T + 1, 2)
    states = np.repeat(trajectory, 2, axis=0)
    commands = np.repeat(instructions[chosen.ravel()], 2, axis=0)
    origin, length, rate = commands.transpose(2, 0, 1)
    kind = np.arange(4 * n) // 2 % 2
    explicit = np.arange(4 * n) % 2
    words = initial_words(states)
    named = words[::2]
    two = words[1::2]
    if domain == "math":
        rule, exception, first, second = "regroup", "augment", "into-first", "into-second"
        action, up, down = "change", "plus", "minus"
    else:
        rule, exception, first, second = "pump", "refill", "to-port", "to-starboard"
        action, up, down = "adjust-levels", "intake", "drain"
        named[:, :, 5] = np.where(rate == 1, W["slow"], W["fast"])
    named[:, :, 2] = np.where(kind[::2, None], W[exception], W[rule])
    named[:, :, 3] = np.where(origin == 1, W[first], W[second])
    named[:, :, 4] = length + 1
    dx, dy = np.diff(trajectory, axis=1).transpose(2, 0, 1)
    two[:, :, 2] = W[action]
    two[:, :, 3] = np.where(dx >= 0, W[up], W[down])
    two[:, :, 4] = np.abs(dx) + 1
    two[:, :, 5] = np.where(dy >= 0, W[up], W[down])
    two[:, :, 6] = np.abs(dy) + 1
    book = np.repeat(np.arange(BOOKS), 4 * PER_BOOK)
    seen = np.repeat(np.arange(n) % 4 != 0, 4)
    mapping = stream(seed, 2).permutation(np.arange(BOOKS) % 2)
    coin = stream(seed, 5)
    half = np.repeat(
        np.concatenate([coin.permutation(np.arange(PER_BOOK) % 2) for _ in range(BOOKS)]), 4
    )
    return Source(words, states, seen, kind, book, mapping, explicit, half)


def novelty(train, test):
    observed = {
        tuple(s + w[2:])
        for traj, ops in zip(train.states.tolist(), train.words.tolist())
        for s, w in zip(traj[:T], ops)
    }
    return np.array(
        [
            tuple(s + w[2:]) not in observed
            for s, w in zip(test.states[:, -2].tolist(), test.words[:, -1].tolist())
        ]
    )
