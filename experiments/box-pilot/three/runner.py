"""Small three-box extension."""

from pathlib import Path
import boxes as B
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from itertools import permutations, product, combinations
import hashlib

ITEM = ["key", "coin", "cup"]
SIDE = ["left", "middle", "right"]
VOC = ITEM + SIDE + "A B swap open wait closed Inside was the".split()
LOC = list(permutations(range(3)))
SW = list(combinations(range(3), 2))
TS = []
VS = []


def text_id(txt):
    if txt not in TS:
        TS.append(txt)
    return 1 + TS.index(txt)


def vid(frame):
    if frame not in VS:
        VS.append(frame)
    return 1 + VS.index(frame)


def place(i, o):
    names = ITEM[:: (-1 if o else 1)]
    return "A " + " ".join(key + " " + SIDE[LOC[i].index(ITEM.index(key))] for key in names)


def call(j):
    return "A open " + SIDE[j]


def closed():
    return ("A", (3, 3, 3), None)


def layout(i):
    return ("A", LOC[i], None)


def move(m):
    if m == -1:
        return ("B", (3, 3, 3), None)
    return ("A", (3, 3, 3), SW[m])


def action(m):
    if m == -1:
        return "B wait"
    i, j = SW[m]
    return "A swap " + SIDE[i] + " " + SIDE[j]


def reveal(j, y):
    return ("A", tuple(y if k == j else 3 for k in range(3)), None)


def describe(fr):
    r, pos, swap = fr
    if r == "B":
        return "B wait"
    if swap is not None:
        return action(SW.index(swap))
    return "A " + " ".join(s + " " + (ITEM + ["closed"])[y] for s, y in zip(SIDE, pos))


def render(fr):
    room, content, swap = fr
    pic = np.zeros((11, 29), np.float32)
    pic[:2, 0:2] = 1
    if room == "B":
        pic[:2, 3:5] = 1
    if swap is not None:
        left, r = [4 + 10 * i for i in swap]
        pic[1, left : r + 1] = 1
        pic[0, [left + 1, r - 1]] = 1
        pic[2, [left + 1, r - 1]] = 1
    for j, item in enumerate(content):
        col = j * 10
        glyph = B.render(("A", 0, item if item < 2 else 2, 2, 0))[3:, :9].copy()
        if item == 2:
            glyph[1:-1, 1:-1] = 0
            glyph[2:6, [2, 6]] = 1
            glyph[5, 2:7] = 1
            glyph[3:5, 7] = 1
        pic[3:, col : col + 9] = glyph
    return pic


def spelling(txt):
    x = np.zeros((7, len(VOC)), np.float32)
    for k, w in enumerate(txt.split()):
        x[k, VOC.index(w)] = 1
    return x.ravel()


TX = np.array([[text_id(place(i, o)) for o in range(2)] for i in range(6)])
VIS = np.array([vid(layout(i)) for i in range(6)])
CLO = vid(closed())
ORDER = np.array([text_id(call(j)) for j in range(3)])
MOVES = {m: [text_id(action(m)), vid(move(m))] for m in (-1, 0, 1, 2)}
OUT = [reveal(j, y) for j, y in product(range(3), repeat=2)]
assert len({render(f).tobytes() for f in VS + OUT}) == len(VS) + 9
assert len({describe(f) for f in VS + OUT}) == len(VS) + 9
TB = B.bank([spelling(s) for s in TS], len(VOC) * 7)
VB = 0.25 * B.bank([render(f).ravel() for f in VS], 319)
DB = 0.25 * B.bank([spelling(describe(f)) for f in VS], 319)
# Each row represents one independent choice of donor placement, word order,
# placement visibility, true arrangement and spoken side, in that order.
CELLS = np.array(list(product(range(6), range(2), range(2), range(6), range(3))))
Z = len(CELLS)


def sched(n, d, k):
    rng = np.random.default_rng(4113 + 1000 * n + 100 * d + k)
    return rng.permutation(rng.integers(0, 3, size=n).tolist() + [-1] * d).tolist()


def data(part):
    grid = [
        (n, d)
        for n, d in product(range(6), repeat=2)
        if ((n - d) % 6 in [2, 5]) == (part == "test")
    ]
    shape = (len(grid) * 12 * Z, 12)
    t = np.zeros(shape, np.int64)
    v = t.copy()
    p = t.copy()
    last = np.empty(len(t), np.int64)
    noun = np.empty_like(last)
    don, o, vis, i, j = CELLS.T
    histories = set()
    for g, (n, d) in enumerate(grid):
        for k in range(12):
            ev = sched(n, d, k)
            sl = slice((12 * g + k) * Z, (12 * g + k + 1) * Z)
            start = t[sl]
            video = v[sl]
            start[:, 0] = TX[i, o]
            video[:, 0] = np.where(vis, VIS[i], CLO)
            state = np.array(LOC)
            for x, m in enumerate(ev, 1):
                start[:, x] = MOVES[m][0]
                video[:, x] = MOVES[m][1]
                if m >= 0:
                    a, b = SW[m]
                    state[:, [a, b]] = state[:, [b, a]]
            end = n + d + 1
            start[:, end] = ORDER[j]
            video[:, end] = CLO
            p[sl] = video
            p[sl, 0] = np.where(vis, VIS[don], CLO)
            last[sl] = end
            noun[sl] = state[i, j]
            # Independently follow the queried position backwards through the actual words.
            for u in range(3):
                pos = SIDE[u]
                for code in reversed(start[0, 1:end]):
                    words = TS[code - 1].split()
                    if words[0] == "A" and pos in words[2:]:
                        pos = next(w for w in words[2:] if w != pos)
                for q in range(6):
                    for named in range(2):
                        tokens = TS[TX[q, named] - 1].split()
                        assert tokens[tokens.index(pos) - 1] == ITEM[state[q, u]]
            histories.update(map(tuple, start[0:72:1].tolist()))
            assert (np.bincount(state[i, j]) == Z // 3).all()
            assert (np.sort(state, 1) == np.arange(3)[None, :]).all()
    # Full factorial means the shuffled video alone is independent of every true placement.
    assert (p.reshape(-1, 6, 3, 12) == p.reshape(-1, 6, 3, 12)[:, :1]).all()
    assert (v.reshape(-1, 3, 12) == v.reshape(-1, 3, 12)[:, :1]).all()
    assert (v[np.arange(len(v)), last] == CLO).all()
    assert (t[np.arange(len(t)), last] == ORDER[np.arange(len(t)) % 3]).all()
    assert (t.reshape(-1, 6, 72, 12) == t.reshape(-1, 6, 72, 12)[:, :1]).all()
    assert (noun.reshape(-1, 6, 72) == noun.reshape(-1, 6, 72)[:, :1]).all()
    assert (t.reshape(-1, 2, 18, 12) == t.reshape(-1, 2, 18, 12)[:, :1]).all()
    seen = np.tile(vis, len(grid) * 12).astype(bool)
    target = 3 * (np.arange(len(t)) % 3) + noun
    return [torch.from_numpy(a) for a in (t, v, p, last, noun, target)], seen, grid, histories


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.t = nn.Linear(TB.shape[1], 48, bias=False)
        self.v = nn.Linear(319, 48, bias=False)
        self.core = nn.GRU(48, 48, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(48, 48), nn.Tanh())
        self.word = nn.Linear(48, len(VOC))
        self.view = nn.Linear(48, 9)

    def forward(self, t, v, last, bank):
        h, _ = self.core(self.t(TB)[t] + self.v(bank)[v])
        r = self.readout(h[torch.arange(len(t)), last])
        return self.word(r), self.view(r)


def armdata(ds, arm):
    t, v, p, last, y, f = ds[0]
    z = (
        p
        if arm == "permuted"
        else v
        if arm in ["pictures", "descriptions"]
        else torch.zeros_like(v)
    )
    return t, z, last, y, f, DB if arm == "descriptions" else VB


@torch.no_grad()
def score(model, ev, arm):
    model.eval()
    t, v, last, y, f, bank = armdata(ev, arm)
    batches = [
        model(t[z : z + 512], v[z : z + 512], last[z : z + 512], bank)
        for z in range(0, len(t), 512)
    ]
    w, scene = [torch.cat(z).double().log_softmax(1).numpy() for z in zip(*batches)]
    goal = f.numpy()
    y = y.numpy()
    i = np.arange(len(t))
    # Neighbouring groups of 18 differ only in coverage.
    hide = (i // 18 ^ 1) * 18 + i % 18
    assert (t[i] == t[hide]).all() and (y[i] == y[hide]).all() and (ev[1][i] != ev[1][hide]).all()
    lp = w[i, y]
    acc = w.argmax(1) == y
    out = {"score": lp, "accuracy": acc, "show": lp - lp[hide], "hidden_accuracy": acc[hide]}
    if arm not in ("words", "side"):
        pred = scene.argmax(1)
        out["all_orders"] = np.repeat((pred == goal).reshape(-1, 3).all(1), 3)
        out["correct_side"] = pred // 3 == goal // 3
    return {
        k: x[ev[1]].reshape(len(ev[2]), -1).mean(1, dtype=float).tolist() for k, x in out.items()
    }


def fit(tr, ev, seed, arm):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 50001)
    model = Reader()
    opt = torch.optim.Adam(model.parameters(), lr=0.004, foreach=False)
    t, v, last, y, f, bank = armdata(tr, arm)
    batches = torch.randperm(len(t), generator=gen).view(-1, 64)
    assert batches.shape == (1944, 64)
    for ids in batches:
        opt.zero_grad(set_to_none=True)
        word, scene = model(t[ids], v[ids], last[ids], bank)
        loss = F.cross_entropy(word, y[ids])
        if arm == "side":
            loss = loss + F.cross_entropy(scene[:, :3], f[ids] // 3)
        elif arm != "words":
            loss = loss + F.cross_entropy(scene, f[ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return dict(
        seed=seed,
        arm=arm,
        parameters=sum(p.numel() for p in model.parameters()),
        grid=ev[2],
        hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        metrics=score(model, ev, arm),
    )
