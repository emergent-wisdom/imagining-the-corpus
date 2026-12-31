"""Two synthetic source corpora, paired list programs, and label-free rasters.

The learner receives only token IDs and (in the history arm) images. The arrays
of counts, trajectory indices, and book IDs below are compiler metadata.
"""

from dataclasses import dataclass
from itertools import product
import numpy as np

M, T = 10, 3
C = M + 1
SHAPE = (2, 10, 20)
PIXELS = int(np.prod(SHAPE))
WORDS = (
    "_",
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "regroup",
    "into-first",
    "into-second",
    "change",
    "plus",
    "minus",
    "pump",
    "to-port",
    "to-starboard",
    "slow",
    "fast",
    "intake",
    "drain",
    "adjust-levels",
    "move",
    "copy",
    "from-A",
    "from-B",
)
W = {w: i for i, w in enumerate(WORDS)}
SLOTS = 7
ED = ("strip", "bars", "book")


def stream(seed, tag):
    return np.random.default_rng(np.random.SeedSequence([seed, tag]))


def frame_table(style):
    """Fixed scale. A unit always paints three pixels in its channel."""
    f = np.zeros((2, C, C, *SHAPE), dtype=np.float32)
    rows = [3, 4, 5] if style == 0 else [5, 7, 9]
    cols = [[3, 4, 5], [14, 15, 16]] if style == 0 else [[1, 3, 5], [11, 13, 15]]
    for a, b in product(range(C), repeat=2):
        f[0, a, b, 0, rows, :a] = 1
        f[0, a, b, 1, rows, a : a + b] = 1
        f[1, a, b, 0, 10 - a :, cols[0]] = 1
        f[1, a, b, 1, 10 - b :, cols[1]] = 1
    assert np.all(f.sum(axis=(-2, -1)) == 3 * np.moveaxis(np.indices((C, C)), 0, 2)[None])
    assert np.all(f.sum(axis=3) <= 1)
    if style == 1:  # flip the two channel colors as well as changing the strokes
        f = f[:, :, :, ::-1]
    return np.ascontiguousarray(f.reshape(-1, PIXELS))


def initial_words(states):
    words = np.zeros((len(states), T, SLOTS), dtype=np.int64)
    words[:, 0, :2] = states[:, 0] + 1
    return words


@dataclass
class Episodes:
    words: np.ndarray  # first two positions are initial number words only at t=0
    states: np.ndarray  # compiler ground truth, one more frame than instructions
    seen: np.ndarray  # allocate both input and training image supervision
    kind: np.ndarray  # 0 = transfers or final moves, 1 = filler or final copies
    book: np.ndarray = None
    random_map: np.ndarray = None

    def notation(self, edition):
        if self.book is None:
            assert edition in (0, 1)
            return np.full(len(self.states), edition, dtype=np.int64)
        mapping = self.random_map[self.book] if edition == 2 else edition
        return np.bitwise_xor(self.kind, mapping)

    def frame_ids(self, edition):
        return (
            self.notation(edition)[:, None] * C * C
            + self.states[:, :, 0] * C
            + self.states[:, :, 1]
        )

    def __len__(self):
        return len(self.states)

    def describe(self, i):
        return [" ".join(WORDS[int(w)] for w in step if w) for step in self.words[i]]


def source(seed, domain, nbook=8, per_book=512):
    """Balanced source. Same multiset of frames at each tick for either mapping.

    For a transfer (x,y) -> (u,v), regroup rows by (u,y). Permute the
    destinations WITHIN each group and visibility stratum, then follow the
    resulting paths. This preserves the distributions of states and marginal
    changes exactly. In the filler lesson each signed change is given explicitly.
    Coincidentally conserving examples are permitted.
    """
    assert domain in ("math", "water") and nbook % 2 == 0 and per_book % 4 == 0
    rng = stream(seed, 1)
    n = nbook * per_book
    book = np.repeat(np.arange(nbook), per_book)
    seen = np.tile(np.arange(per_book) % 4 != 0, nbook)
    states = np.zeros((n, T + 1, 2), np.int64)
    states[:, 0] = rng.integers(1, M, (n, 2))
    directions = [-2, -1, 1, 2] if domain == "math" else [-4, -2, -2, -1, 1, 2, 2, 4]
    deltas = np.asarray(directions)
    for t in range(T):
        x, y = states[:, t, 0], states[:, t, 1]
        newx = x[:, None] + deltas
        newy = y[:, None] - deltas
        allowed = (newx >= 0) & (newx <= M) & (newy >= 0) & (newy <= M)
        assert allowed.any(axis=1).all()
        choice = (rng.random(allowed.shape) * allowed).argmax(1)
        states[:, t + 1, 0] = x + deltas[choice]
        states[:, t + 1, 1] = y - deltas[choice]
    filler = np.zeros_like(states)
    filler[:, 0] = states[:, 0]
    idx = np.arange(n)
    for t in range(T):
        key = ((book * 2 + seen) * C + states[:, t + 1, 0]) * C + states[:, t, 1]
        ordered = key.argsort(kind="stable")
        shuffled = np.lexsort((rng.random(n), key))
        perm = np.empty(n, np.int64)
        perm[ordered] = shuffled
        assert np.array_equal(key[perm], key)
        idx = perm[idx]
        filler[:, t + 1] = states[idx, t + 1]
    dx, dy = np.diff(filler, axis=1).transpose(2, 0, 1)
    d = np.diff(states[:, :, 0], axis=1)
    w = initial_words(states)
    v = initial_words(filler)
    if domain == "math":
        w[:, :, 2] = W["regroup"]
        w[:, :, 3] = np.where(d > 0, W["into-first"], W["into-second"])
        w[:, :, 4] = abs(d) + 1
        action, up, down = "change", "plus", "minus"
    else:
        w[:, :, 2] = W["pump"]
        w[:, :, 3] = np.where(d > 0, W["to-port"], W["to-starboard"])
        # One or two time units at a flow rate of one or two units per tick.
        fast = (abs(d) == 4) | ((abs(d) == 2) & (rng.random(d.shape) < 0.5))
        w[:, :, 4] = abs(d) // (1 + fast) + 1
        w[:, :, 5] = np.where(fast, W["fast"], W["slow"])
        action, up, down = "adjust-levels", "intake", "drain"
    v[:, :, 2] = W[action]
    v[:, :, 3] = np.where(dx > 0, W[up], W[down])
    v[:, :, 4] = abs(dx) + 1
    v[:, :, 5] = np.where(dy > 0, W[up], W[down])
    v[:, :, 6] = abs(dy) + 1
    assert not (dx == 0).any() and not (dy == 0).any()
    assert ((dx + dy) != 0).mean() > 0.28
    ep = Episodes(
        np.concatenate((w, v)),
        np.concatenate((states, filler)),
        np.tile(seen, 2),
        np.repeat(np.arange(2), n),
        np.tile(book, 2),
        stream(seed, 2).permutation(np.arange(nbook) % 2),
    )
    for j in range(nbook):
        for vis in (True, False):
            pick = (book == j) & (seen == vis)
            for t in range(T + 1):

                def count(s):
                    return np.bincount(s[pick, t, 0] * C + s[pick, t, 1], minlength=C * C)

                assert np.array_equal(count(states), count(filler))
    return ep


def execute(pair, source, amount, copy):
    """List-length semantics. Returns None if outside the rendered range."""
    x, y = pair if source == 0 else pair[::-1]
    if x < amount or y + amount > M:
        return None
    nxt = (x if copy else x - amount, y + amount)
    return nxt if source == 0 else nxt[::-1]


def program_dataset(rows, visible):
    states = np.asarray([r[0] for r in rows], np.int64)
    instructions = np.asarray([r[1] for r in rows], np.int64)
    w = initial_words(states)
    w[:, :, 2] = np.where(instructions[:, :, 2], W["copy"], W["move"])
    w[:, :, 3] = np.where(instructions[:, :, 0], W["from-B"], W["from-A"])
    w[:, :, 4] = instructions[:, :, 1] + 1
    return Episodes(w, states, np.asarray(visible, dtype=bool), instructions[:, -1, 2].copy())


ACTIONS = list(product([0, 1], [1, 2]))


def pure_programs(seed, n_programs=256, dev_count=0):
    """Both pure versions use identical initial words, sides and amounts."""
    assert n_programs % 8 == 0 and dev_count % 2 == 0
    candidates = []
    for a, b in product(range(1, 9), repeat=2):
        for seq in product(ACTIONS, repeat=T):
            paths = [[(a, b)], [(a, b)]]
            for side, k in seq:
                for copy in (0, 1):
                    nxt = execute(paths[copy][-1], side, k, copy)
                    if nxt is None:
                        break
                    paths[copy].append(nxt)
                else:
                    continue
                break
            else:
                candidates.append([(paths[c], [(s, k, c) for s, k in seq]) for c in (0, 1)])
    ids = stream(seed, 3).permutation(len(candidates))[: (n_programs + dev_count) // 2]
    all_rows = [row for i in ids for row in candidates[i]]
    assert len(all_rows) == n_programs + dev_count
    train = program_dataset(all_rows[:n_programs], np.arange(n_programs) // 2 % 4 != 0)
    dev = program_dataset(all_rows[n_programs:], np.ones(dev_count)) if dev_count else None
    return train, dev


def mixed_programs(seed, n_prefix=256):
    """Each prefix has eight endings, alternating move and copy within pairs."""
    rng = stream(seed, 4)
    assert n_prefix % 2 == 0
    rows = []
    for order in [(0, 1), (1, 0)]:
        choices = []
        for a, b in product(range(1, 9), repeat=2):
            for seq in product(ACTIONS, repeat=2):
                start = [(a, b)]
                ops = []
                for (s, k), copy in zip(seq, order):
                    nxt = execute(start[-1], s, k, copy)
                    if nxt is None:
                        break
                    start.append(nxt)
                    ops.append((s, k, copy))
                else:
                    if all(2 <= v <= M - 2 for v in start[-1]):
                        choices.append((start, ops))
        for i in rng.choice(len(choices), n_prefix // 2, replace=False):
            start, ops = choices[i]
            for (s, k), copy in product(ACTIONS, [0, 1]):
                last = execute(start[-1], s, k, copy)
                assert last is not None
                rows.append((start + [last], ops + [(s, k, copy)]))
    ep = program_dataset(rows, np.ones(len(rows)))
    assert np.array_equal(ep.states[::2, :-1], ep.states[1::2, :-1])
    assert len(np.unique(ep.words[:, :-1].reshape(len(ep), -1), axis=0)) == n_prefix
    return ep
