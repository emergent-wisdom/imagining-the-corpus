"""Separate diagnostic. Whole ordered pairs are absent from every training state."""

from functools import lru_cache
from itertools import product
import numpy as np
from source import BOOKS, PER_BOOK, Source, families, stream, initial_words, W, novelty
from data import C, T, M, program_dataset, execute, ACTIONS
from audit import replay, check_frames

HELD_STARTS = {"math": 61001, "water": 71001}


@lru_cache(maxsize=1)
def prefixes():
    by_state = {}
    for order in [(0, 1), (1, 0)]:
        for initial in product(range(1, 9), repeat=2):
            for steps in product(ACTIONS, repeat=2):
                ops = [(s, k, c) for (s, k), c in zip(steps, order)]
                prior = [initial]
                for op in ops:
                    after = execute(prior[-1], *op)
                    if after is None:
                        break
                    prior.append(after)
                else:
                    if all(2 <= v <= M - 2 for v in after):
                        by_state.setdefault(after, [[], []])[order[0]].append((prior, ops))
    valid = {s: cases for s, cases in by_state.items() if min(map(len, cases)) >= 8}
    assert len(valid) == 45
    return valid


def held_pairs(seed):
    options = sorted(prefixes())
    rng = stream(seed, 51)
    return [options[i] for i in rng.choice(len(options), 16, replace=False)]


def eligible_families(domain, held):
    states, actions = families(domain)
    forbidden = np.zeros((C, C), dtype=bool)
    forbidden[tuple(np.asarray(held).T)] = True
    allow = ~forbidden[states[..., 0], states[..., 1]].any(axis=(1, 2))
    return states[allow], actions[allow]


def train_programs(seed, held):
    states, ops = eligible_families("math", held)
    ids = stream(seed, 3).permutation(len(states))[:128]
    rows = [(states[i, c], [(s, k, c) for s, k, _ in ops[i]]) for i in ids for c in (0, 1)]
    return program_dataset(rows, np.arange(len(rows)) // 2 % 4 != 0)


def test_programs(seed, held):
    rng = stream(seed, 4)
    rows = []
    for order in (0, 1):
        for state in held:
            possible = prefixes()[state][order]
            for i in rng.choice(len(possible), 8, replace=False):
                prior, ops = possible[i]
                assert prior[-1] == state
                for (s, k), c in product(ACTIONS, (0, 1)):
                    result = execute(state, s, k, c)
                    assert result is not None
                    rows.append((prior + [result], ops + [(s, k, c)]))
    return program_dataset(rows, np.ones(len(rows), dtype=bool))


def check_holdout(src, train, test, style, held):
    check_frames(style)
    for ep in (src, train, test):
        replay(ep)
        assert np.all(ep.words[:, 1:, :2] == 0)
    assert (len(src), len(train), len(test)) == (8192, 256, 2048)
    assert src.seen.mean() == train.seen.mean() == 0.75 and test.seen.all()
    assert np.all(train.words[::2, :, 2] == W["move"]) and np.all(
        train.words[1::2, :, 2] == W["copy"]
    )
    assert np.all((train.words[::2] != train.words[1::2]).sum(axis=(1, 2)) == T)
    assert np.all(train.seen[::2] == train.seen[1::2])
    assert np.all(test.words[:, 0, 2] != test.words[:, 1, 2])
    assert len(np.unique(test.words[:, :2].reshape(2048, -1), axis=0)) == 256
    assert len(np.unique(test.words.reshape(2048, -1), axis=0)) == 2048
    assert np.all(test.words[::2, -1, 2] == W["move"]) and np.all(
        test.words[1::2, -1, 2] == W["copy"]
    )
    assert np.all((test.words[::2] != test.words[1::2]).sum(axis=(1, 2)) == 1)
    assert np.array_equal(test.states[::2, :-1], test.states[1::2, :-1])
    assert np.array_equal(src.states[::2], src.states[1::2])
    assert np.all((src.words[::4] != src.words[2::4]).sum(axis=(1, 2)) == T)
    assert np.all(src.seen.reshape(-1, 4) == src.seen[::4, None])
    assert len(src.random_map) == 8 and src.random_map.sum() == 4
    for e in range(3):
        fixed = src.edition("fixed")
        ids = fixed.frame_ids(e).reshape(-1, 2, T + 1)
        assert np.all(abs(ids[:, 0] - ids[:, 1]) == C * C)
        assert np.all(fixed.notation(e)[::2] == src.notation(e)[::2])
        assert np.all(src.notation(e) == (src.random_map[src.book] if e == 2 else e))
    for k, j in (("mix", 0.5), ("rule", 0), ("exception", 1)):
        mask = src.edition(k).seen
        assert np.all(mask.reshape(-1, 4).sum(1) == 2) and np.all(mask[::2] == mask[1::2])
        for b in range(8):
            assert src.kind[mask & (src.book == b)].mean() == j
    checks = dict(
        transitions=int(sum(len(ep) * T for ep in (src, train, test))),
        book_map=src.random_map.tolist(),
        n_new=len(test),
        n_both_new=len(test) // 2,
        validated=True,
    )
    excluded = set(held)
    assert len(excluded) == 16
    for ep in (src, train):
        present = set(map(tuple, ep.states.reshape(-1, 2).tolist()))
        assert not present.intersection(excluded)
    pre, n = np.unique(test.states[:, -2], axis=0, return_counts=True)
    assert set(map(tuple, pre.tolist())) == excluded and np.all(n == 128)
    assert novelty(train, test).all()
    for order in ("move", "copy"):
        subset = test.words[:, 0, 2] == W[order]
        _, counts = np.unique(test.states[subset, -2], axis=0, return_counts=True)
        assert np.all(counts == 64)
    checks.update(held=[list(e) for e in held], complete_exclusion=True)
    return checks


# Use the same source compiler on the filtered pool.
def restricted_source(seed, domain, held):
    rng = stream(seed, 1)
    pool, instructions = eligible_families(domain, held)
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
