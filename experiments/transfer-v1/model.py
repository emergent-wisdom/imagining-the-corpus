"""Small recurrent, event-level learner. No symbolic operations inside the network."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from data import WORDS, SLOTS, PIXELS, C, stream, frame_table


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


class Learner(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.words = nn.Embedding(len(WORDS), 16, padding_idx=0)
        self.eye = nn.Sequential(nn.Linear(PIXELS, 80), nn.GELU(), nn.LayerNorm(80))
        self.rnn = nn.GRU(SLOTS * 16 + 80, width, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.answer = nn.Linear(width, 2 * C)
        self.scene = nn.Linear(width, PIXELS)

    def forward(self, words, past, visible):
        text = self.words(words).flatten(2)
        view = self.eye(past) * visible
        h, _ = self.rnn(torch.cat((text, view), dim=2))
        h = self.norm(h)
        return self.answer(h).reshape(*words.shape[:2], 2, C), self.scene(h)


def initialized(seed):
    torch.manual_seed(seed)
    return Learner()


class Batch:
    def __init__(self, ep, edition, style):
        self.words = torch.from_numpy(ep.words)
        self.answers = torch.from_numpy(ep.states[:, 1:].copy())
        self.eligible = torch.from_numpy(ep.seen.astype(np.float32))[:, None, None]
        self.ids = torch.from_numpy(ep.frame_ids(edition))
        self.images = torch.from_numpy(frame_table(style))

    def tensors(self, ix, condition):
        assert condition in ("full", "target", "text")
        eligible = self.eligible[ix]
        see = eligible if condition == "full" else torch.zeros_like(eligible)
        predict = eligible if condition != "text" else torch.zeros_like(eligible)
        idx = self.ids[ix]
        return (
            (self.words[ix], self.images[idx[:, :-1]], see),
            self.answers[ix],
            self.images[idx[:, 1:]],
            predict,
        )


def fit(model, ep, edition, style, condition, seed, stage, epochs, bs, lr, callback=None):
    """Same order for all paired fits. No cross-epoch hidden state."""
    batch = Batch(ep, edition, style)
    rng = stream(seed, 10 if stage == "source" else 11)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, foreach=False)
    assert len(ep) % bs == 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.from_numpy(rng.permutation(len(ep)))
        loss_sums = np.zeros(2, dtype=float)
        for ix in order.split(bs):
            inputs, truth, next_frame, mask = batch.tensors(ix, condition)
            opt.zero_grad(set_to_none=True)
            out, image = model(*inputs)
            nl = F.cross_entropy(out.reshape(-1, C), truth.reshape(-1)) * 2
            vl = (
                F.binary_cross_entropy_with_logits(image, next_frame, reduction="none") * mask
            ).mean()
            loss = nl + 2 * vl
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            loss_sums += [nl.item(), vl.item()]
        history.append((loss_sums * bs / len(ep)).tolist())
        if callback:
            callback(epoch, model, history[-1])
    return history


@torch.no_grad()
def logits(model, ep, edition, style, condition, mode="history"):
    """Only frames 0,1,2 are looked up. Frame 3 is always inaccessible."""
    model.eval()
    frame_ids = ep.frame_ids(edition)[:, :-1]
    bank = torch.from_numpy(frame_table(style))
    past = bank[torch.from_numpy(frame_ids)]
    visible = torch.zeros((*frame_ids.shape, 1))
    if condition == "full":
        if mode == "history":
            visible[:] = 1
        elif mode == "last":
            visible[:, -1] = 1
        elif mode == "lag":
            visible[:, :-1] = 1
        elif mode != "words":
            raise ValueError(mode)
    out, _ = model(torch.from_numpy(ep.words), past, visible)
    return out[:, -1]


def scores(out, ep):
    target = torch.from_numpy(ep.states[:, -1].copy())
    logp = out.log_softmax(-1).gather(-1, target[:, :, None]).squeeze(-1).sum(-1)
    pred = out.argmax(-1)
    ok = pred.eq(target).all(-1)
    return logp.double().numpy(), ok.numpy(), pred.numpy()


def assess(model, ep, ed, style, cond, mode):
    lp, ok, _ = scores(logits(model, ep, ed, style, cond, mode), ep)
    return (round(float(lp.mean()), 4), round(100 * float(ok.mean()), 2))
