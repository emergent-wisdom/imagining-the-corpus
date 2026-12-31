"""An alternative image bank for the unchanged learner. No model or optimizer changes."""

from functools import lru_cache
import numpy as np
from lessons import N, WIDTH, bank, rng, SHAPE, Episodes, PIXELS

VIEWS = ("anchor", "moving", "circle")
COUNT = 978  # 489 legal pictures on each axis


@lru_cache(maxsize=1)
def picture_set():
    keys = [
        (a * 17 + b) * 17 + k
        for a in WIDTH
        for b in WIDTH
        for k in range(max(0, a + b - N), min(a, b) + 1)
    ]
    keys = keys + [v + 17**3 for v in keys]
    codes = np.full(len(bank()), -1, dtype=np.int64)
    codes[keys] = np.arange(COUNT)
    base = bank()[keys].reshape(COUNT, *SHAPE)
    assert np.array_equal(base[489:], base[:489].swapaxes(-2, -1))
    layers = []
    for i in range(N):
        x = np.roll(base[:489], i, axis=-1)
        layers.append(np.concatenate([x, x.swapaxes(-2, -1)]))
    partial = base.copy()
    partial[:, 0] = 0
    layers.append(partial)
    images = np.concatenate(layers, axis=0).reshape(-1, PIXELS)
    return codes, images


class Render(Episodes):
    def __init__(self, ep, view, offset, half=None):
        assert view in VIEWS
        visible = ep.seen.copy()
        if half is not None:
            assert view == "anchor" and ep.domain == "g" and half in (0, 1)
            visible &= ep.mix[ep.book] == half
            assert visible.sum() == 2304
        super().__init__(ep.rows, ep.domain, visible, ep.book, ep.mix, ep.words)
        offset = np.broadcast_to(np.asarray(offset, dtype=np.int64), (len(ep),))
        assert np.all((0 <= offset) & (offset < N))
        self.layer = offset if view == "circle" else np.full(len(ep), N if view == "moving" else 0)

    def images(self, layout, negative=0):
        assert negative == 0
        base = picture_set()[0][super().images(layout)]
        assert (base >= 0).all()
        return base + COUNT * self.layer[:, None]


def draws(seed, src, tr):
    return [
        rng(seed, tag).integers(0, N, len(e) // 2).repeat(2) for tag, e in [(89, src), (90, tr)]
    ]


def ids_for(view):
    return range(N if view == "circle" else 1)


def validate_bank():
    codes, pixels = picture_set()
    # Check every cell against a membership predicate that does not use np.roll.
    for view in VIEWS:
        for i in ids_for(view):
            loc = (np.arange(N) - i) % N
            for ax in [0, 1]:
                legal = np.where(codes[ax * 17**3 : (ax + 1) * 17**3] >= 0)[0]
                idx = codes[legal + ax * 17**3]
                a, b, k = (
                    (legal // 17**2)[:, None],
                    ((legal // 17) % 17)[:, None],
                    (legal % 17)[:, None],
                )
                stack = pixels[idx + (N if view == "moving" else i) * COUNT].reshape(-1, *SHAPE)
                if ax:
                    stack = stack.swapaxes(-1, -2)
                assert np.all(stack == stack[:, :, :1])
                p, q = stack[:, :, 0].astype(bool).transpose(1, 0, 2)
                assert np.array_equal(q, ((loc >= a - k) & (loc < a - k + b)))
                if view == "moving":
                    assert not p.any()
                else:
                    assert np.array_equal(p, loc < a)
                    assert np.array_equal((p & q).sum(1), k[:, 0])
                    assert np.array_equal((p | q).sum(1), (a + b - k)[:, 0])
                if not i:
                    assert np.array_equal(N - np.argmax(q[:, ::-1], axis=1), (a + b - k)[:, 0])
    return COUNT * (N + 2)
