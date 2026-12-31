"""One small GRU for both subjects. It receives ordinary tokens and flattened pixels."""

from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from lessons import N, PIXELS, SLOTS, WORDS, rng, bank


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


class Learner(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(len(WORDS), 16, padding_idx=0)
        self.eye = nn.Sequential(nn.Linear(PIXELS, 80), nn.GELU(), nn.LayerNorm(80))
        self.rnn = nn.GRU(SLOTS * 16 + 80, 128, batch_first=True)
        self.norm = nn.LayerNorm(128)
        self.answer = nn.Linear(128, 2 * (N + 1))
        self.scene = nn.Linear(128, PIXELS)

    def forward(self, words, past, visibility):
        z = self.words(words).flatten(2)
        eye = self.eye(past) * visibility
        out, _ = self.rnn(torch.cat([z, eye], dim=-1))
        out = self.norm(out)
        return self.answer(out).reshape(*words.shape[:2], 2, N + 1), self.scene(out)


def initialize(seed):
    torch.manual_seed(seed)
    return Learner()


@lru_cache(maxsize=1)
def raster():
    return torch.from_numpy(bank()).float()


def digits(rows):
    a, b = rows[:, :2].T
    k = rows[:, 2:5]
    eye = np.eye(N + 1, dtype=np.float32)
    u = eye[
        np.stack(
            [np.broadcast_to(a[:, None], k.shape), np.broadcast_to(b[:, None], k.shape), k], axis=-1
        )
    ]
    return torch.from_numpy(
        np.pad(u.reshape(len(rows), 3, -1), ((0, 0), (0, 0), (0, PIXELS - 3 * (N + 1))))
    )


class Inputs:
    """Only frames 0,1,2. Never index a final frame or an answer here."""

    def __init__(self, ep, axis, neg, mode):
        assert mode in ("full", "targets", "text", "numbers", "hidden")
        self.words = torch.from_numpy(ep.words)
        self.visual = torch.from_numpy(ep.seen.astype(np.float32))[:, None, None]
        self.mask = self.visual if mode in ("full", "numbers") else torch.zeros_like(self.visual)
        if mode == "numbers":
            self.past = digits(ep.rows)
        elif mode == "full":
            # Slice IDs before any lookup. The next frame is never passed to this method.
            self.past = raster()[torch.from_numpy(ep.images(axis, neg)[:, :3])]
        else:
            self.past = torch.zeros((len(ep), 3, PIXELS))

    def take(self, idx):
        return self.words[idx], self.past[idx], self.mask[idx]


def fit(net, ep, axis, neg, mode, seed, stage, callback=None):
    assert stage in ("source", "target") and mode != "hidden"
    passes, bs, lr, tag = (5, 128, 0.003, 10) if stage == "source" else (8, 32, 0.0015, 11)
    assert len(ep) % bs == 0
    data = Inputs(ep, axis, neg, mode)
    truth = torch.from_numpy(ep.y)
    next_image = raster()[torch.from_numpy(ep.images(axis, neg)[:, 1:])]
    mask = data.visual if mode != "text" else torch.zeros_like(data.visual)
    random = rng(seed, tag)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, foreach=False)
    losses = []
    for epoch in range(1, passes + 1):
        net.train()
        order = torch.from_numpy(random.permutation(len(ep)))
        epochloss = np.zeros(2, dtype=float)
        for ix in order.split(bs):
            opt.zero_grad(set_to_none=True)
            out, image = net(*data.take(ix))
            numbers = F.cross_entropy(out.reshape(-1, N + 1), truth[ix].flatten()) * 2
            pixels = (
                F.binary_cross_entropy_with_logits(image, next_image[ix], reduction="none")
                * mask[ix]
            ).mean()
            loss = numbers + 2 * pixels
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            epochloss += [numbers.item(), pixels.item()]
        losses.append((epochloss * bs / len(ep)).tolist())
        if callback:
            callback(epoch, net)
    return losses


@torch.no_grad()
def predict(net, inp):
    net.eval()
    out, _ = net(*inp.take(slice(None)))
    return out[:, -1]


@torch.no_grad()
def save_scores(net, inp, last, raw, key):
    dist = predict(net, inp)
    pred = dist.argmax(dim=-1).numpy().astype(np.uint8)
    gold_logp = dist.log_softmax(dim=-1).gather(-1, last[:, :, None]).squeeze(-1).numpy()
    assert np.isfinite(gold_logp).all() and key + "_pred" not in raw
    raw[key + "_pred"] = pred
    raw[key + "_logp"] = gold_logp
