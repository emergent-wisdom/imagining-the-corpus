"""Finite two-room grammar, exact raster frames, matched descriptions and split checks."""

from itertools import product
from dataclasses import dataclass
import numpy as np
import torch

WORDS = "key coin A B left right swap boxes open choose Inside was the thin thick closed still moving".split()
ITEM, SIDE, BORDER = WORDS[:2], WORDS[4:6], WORDS[13:15]
WIDTH, HEIGHT = 19, 11
P = WIDTH * HEIGHT
NOUN = [WORDS.index(w) for w in ITEM]


def phrase(room, key, order):
    return " ".join(
        [room, ITEM[order], SIDE[order ^ key], ITEM[1 - order], SIDE[(1 - order) ^ key]]
    )


def command(side, paraphrase):
    return "A " + ("choose" if paraphrase else "open") + " " + SIDE[side]


TEXT = sorted(
    {phrase(r, k, a) for r in "AB" for k, a in product(range(2), repeat=2)}
    | {r + " swap boxes" for r in "AB"}
    | {command(j, p) for j, p in product(range(2), repeat=2)}
)
TI = {s: i + 1 for i, s in enumerate(TEXT)}


# A frame contains an active-room mark, a line style and two boxes. Left-to-right
# content codes 0 and 1 designate the two glyphs, 2 designates a closed lid.
def placement(room, style, key, seen):
    return (room, style, key, 1 - key, 0) if seen else (room, style, 2, 2, 0)


def motion(room, style):
    return (room, style, 2, 2, 1)


def reveal(style, side, item):
    return ("A", style, item, 2, 0) if side == 0 else ("A", style, 2, item, 0)


def desc(f):
    r, s, left, k, m = f
    names = ITEM + ["closed"]
    return " ".join(
        [r, BORDER[s], "left", names[left], "right", names[k], "moving" if m else "still"]
    )


def render(f):
    r, s, left, k, m = f
    pic = np.zeros((HEIGHT, WIDTH), np.float32)
    pic[0:2, 0:2] = 1
    if r == "B":
        pic[0:2, 3:5] = 1
    if m:
        pic[1, 6:14] = 1
        pic[0, [7, 12]] = 1
        pic[2, [7, 12]] = 1
    for x, kind in [(0, left), (10, k)]:
        pic[3:11, x] = 1
        pic[3:11, x + 8] = 1
        pic[[3, 10], x : x + 9] = 1
        if s:
            pic[4:10, [x + 1, x + 7]] = 1
        if kind == 2:
            pic[5, x + 1 : x + 8] = 1
            pic[5:7, x + 4] = 1
        else:
            art = (
                ["01000", "10100", "01111", "00001", "00000"]
                if kind == 0
                else ["01110", "10001", "10001", "10001", "01110"]
            )
            for y, row in enumerate(art):
                pic[4 + y, x + 2 : x + 7] = list(map(int, row))
    return pic


FRAMES = sorted(
    {placement(r, s, i, v) for r in "AB" for s, i, v in product(range(2), repeat=3)}
    | {motion(r, s) for r in "AB" for s in range(2)}
)
VI = {f: i + 1 for i, f in enumerate(FRAMES)}
# The scene head chooses an entire reveal, never a component of a teacher-forced target.
# Use a common line weight at reveal so predicting the style is never required.
OUT = [reveal(0, *c) for c in product(range(2), repeat=2)]
OI = {f: i for i, f in enumerate(OUT)}


def spelling(s, size):
    z = np.zeros((size, len(WORDS)), np.float32)
    for i, w in enumerate(s.split()):
        z[i, WORDS.index(w)] = 1
    return z.ravel()


def bank(rows, width):
    x = np.stack(rows)
    x = x - x.mean(0)
    x = x * np.sqrt(np.float32(width) / np.sum(x * x, axis=-1).mean())
    arr = np.zeros((len(rows) + 1, width), np.float32)
    arr[1:, : x.shape[1]] = x
    return torch.from_numpy(arr)


TB = bank([spelling(s, 5) for s in TEXT], 5 * len(WORDS))
VB = bank([render(f).ravel() for f in FRAMES], P)
DB = bank([spelling(desc(f), 7) for f in FRAMES], P)
NMAX = 17
# Rows within each block are the full factorial. Toggling a bit selects
# its exact matched partner, including the partner with the other instruction.
VARS = ["akey", "request", "bkey", "va", "vb", "style", "order", "paraphrase", "copy"]
BITS = {name: 1 << (len(VARS) - 1 - j) for j, name in enumerate(VARS)}
CELLS = np.array(list(product(range(2), repeat=len(VARS))), np.int64)
Z = len(CELLS)


def families(part):
    which = {"train": (0, 1, 4, 7), "dev": (3, 6), "test": (2, 5)}[part]
    return [(n, d) for n, d in product(range(8), repeat=2) if (n - d) % 8 in which]


def interleave(n, d, k):
    # Balance the position of A movements relative to B, independently of all content.
    rng = np.random.default_rng(8731 + 100 * n + 10 * d)
    first = rng.permutation(["A"] * n + ["B"] * d).tolist()
    return first if k == 0 else first[::-1]


def simulate(akey, order, events):
    # Independent state-based oracle for the answer, without parity in the generator.
    boxes = ITEM.copy()
    if akey:
        boxes.reverse()
    for r in events:
        if r == "A":
            boxes.reverse()
    return ITEM.index(boxes[order])


@dataclass
class Episodes:
    ids: torch.Tensor
    last: torch.Tensor
    noun: torch.Tensor
    frame: torch.Tensor
    shuffled_frame: torch.Tensor
    grid: list
    cells: np.ndarray

    def __len__(self):
        return self.last.shape[0]

    def tensors(self, arm):
        history, target, shuffle_target = ARMS[arm]
        col = 2 if history == "P" else 1
        vis = self.ids[:, :, col] if history != "0" else torch.zeros_like(self.ids[:, :, col])
        pictures = DB if history == "D" else VB
        labels = self.shuffled_frame if shuffle_target else self.frame
        return (
            (self.ids[:, :, 0].contiguous(), vis.contiguous(), self.last, self.noun, labels),
            pictures,
            target,
        )


# Same frame/description target can be decoded into exactly one diagram or sentence.
ARMS = {
    "text": ("0", False, False),
    "target": ("0", True, False),
    "see": ("V", False, False),
    "both": ("V", True, False),
    "describe": ("D", True, False),
    "read": ("D", False, False),
    "permute": ("P", True, True),
    "perm_history": ("P", True, False),
}


def dataset(part):
    grid = families(part)
    size = len(grid) * 2 * Z
    ids = np.zeros((size, NMAX, 3), np.int64)
    last = np.empty(size, np.int64)
    labels = np.empty((size, 3), np.int64)
    cells = np.tile(CELLS, (len(grid) * 2, 1))
    a, j, b, va, vb, s, o, p, c = CELLS.T
    get = np.vectorize(
        lambda r, style, key, visible: VI[placement(r, style, key, visible)], otypes=[np.int64]
    )
    pl_a = get("A", s, a, va)
    pl_perm = get("A", s, c, va)
    pl_b = get("B", s, b, vb)
    txt_a = np.array([TI[phrase("A", i, h)] for i, h in zip(a, o)])
    txt_b = np.array([TI[phrase("B", i, 0)] for i in b])
    instr = np.array([TI[command(k, h)] for k, h in zip(j, p)])
    closed = get("A", s, 0, 0)
    moves = {r: np.array([VI[motion(r, q)] for q in s]) for r in "AB"}
    for g, (n, d) in enumerate(grid):
        for k in range(2):
            events = interleave(n, d, k)
            start = (2 * g + k) * Z
            block = slice(start, start + Z)
            x = ids[block]
            x[:, 0, :] = np.stack([txt_a, pl_a, pl_perm], 1)
            x[:, 1, :] = np.stack([txt_b, pl_b, pl_b], 1)
            for t, r in enumerate(events, 2):
                x[:, t, 0] = TI[r + " swap boxes"]
                x[:, t, 1:] = moves[r][:, None]
            end = len(events) + 2
            x[:, end, :] = np.stack([instr, closed, closed], 1)
            last[block] = end
            answers = np.array([[simulate(i, h, events) for h in range(2)] for i in range(2)])
            y = answers[a, j]
            ys = answers[c, j]
            labels[block] = np.stack([y, j * 2 + y, j * 2 + ys], 1)
    return Episodes(
        torch.from_numpy(ids),
        torch.from_numpy(last),
        *torch.from_numpy(labels).T.contiguous(),
        grid,
        cells,
    )


def checks(part):
    assert len(set(TEXT)) == len(TEXT)
    assert len({render(f).tobytes() for f in FRAMES + OUT}) == len(FRAMES) + len(OUT)
    assert len({desc(f) for f in FRAMES + OUT}) == len(FRAMES) + len(OUT)
    assert all(OUT[2 * j + y] == reveal(0, j, y) for j, y in product(range(2), repeat=2))
    assert simulate(0, 1, ["A"]) == 0 and simulate(0, 0, ["A"]) == 1
    assert len(set.union(*(set(families(p)) for p in ["train", "dev", "test"]))) == 64
    assert sum(len(families(p)) for p in ["train", "dev", "test"]) == 64
    data = dataset(part)
    idx = np.arange(len(data))
    a, j, b, va, vb, s, o, p, c = data.cells.T
    n, d = np.repeat(data.grid, 2 * Z, axis=0).T
    t, v, sh = data.ids.numpy().transpose(2, 0, 1)
    y, target, shift = [z.numpy() for z in [data.noun, data.frame, data.shuffled_frame]]
    assert np.array_equal(y, a ^ j ^ (n % 2))
    assert np.array_equal(target, 2 * j + y)
    assert np.array_equal(shift, 2 * j + (c ^ j ^ (n % 2)))
    assert np.array_equal(data.last.numpy(), n + d + 2)
    assert (t[idx, data.last.numpy()] > 0).all()
    assert ((t > 0) == (v > 0)).all() and ((v > 0) == (sh > 0)).all()
    assert (t[:, 0] > 0).all()
    assert (v[:, 1:] == sh[:, 1:]).all()
    assert (v == v[idx ^ BITS["request"]]).all() and (y != y[idx ^ BITS["request"]]).all()
    assert (v[idx, data.last.numpy()] == v[idx ^ BITS["akey"], data.last.numpy()]).all()
    assert (t == t[idx ^ BITS["va"]]).all() and (v[:, 1:] == v[idx ^ BITS["va"], 1:]).all()
    assert (v[:, 0] != v[idx ^ BITS["va"], 0]).all()
    assert (sh == sh[idx ^ BITS["akey"]]).all() and (y != y[idx ^ BITS["akey"]]).all()
    assert (t == t[idx ^ BITS["copy"]]).all() and (v == v[idx ^ BITS["copy"]]).all()
    assert (shift != shift[idx ^ BITS["copy"]]).all()
    assert (target == target[idx ^ BITS["copy"]]).all()
    assert (y == shift % 2).mean() == 0.5
    assert (v[idx[va == 0]] == v[idx[va == 0] ^ BITS["akey"]]).all()
    assert (y != y[idx ^ BITS["akey"]]).all() and (t[:, 1:] == t[idx ^ BITS["akey"], 1:]).all()
    assert (t == t[idx ^ BITS["style"]]).all()
    assert (y == y[idx ^ BITS["bkey"]]).all() and (y == y[idx ^ BITS["vb"]]).all()
    print(
        part,
        len(data.grid),
        "families",
        len(data),
        "presentations. Balance and event-isolation checks passed.",
    )
    return data
