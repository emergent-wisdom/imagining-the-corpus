"""Last exploratory binary probe, the side spoken in the order."""

import torch
from torch.nn import functional as F
from pilot import Reader, measure
import numpy as np


def side_probe(train, test, seed, repeat=False):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 50001)
    model = Reader(48)
    opt = torch.optim.Adam(model.parameters(), lr=0.004, foreach=False)
    (t, v, last, w, f), bank, _ = train.tensors("target")
    assert not v.any() and torch.equal(f % 2, w)
    side = f // 2
    assert np.array_equal(side.numpy(), train.cells[:, 1])
    target = w if repeat else side
    checkpoints = {}
    updates = len(train) // 64
    for step in range(1, 2049):
        col = (step - 1) % updates
        if not col:
            batches = torch.randperm(len(train), generator=gen).view(updates, 64)
        ids = batches[col]
        opt.zero_grad(set_to_none=True)
        words, views = model(t[ids], v[ids], last[ids], bank)
        loss = F.cross_entropy(words, w[ids]) + F.cross_entropy(views[:, :2], target[ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step in [256, 512, 1024, 1536, 2048]:
            checkpoints[str(step)] = measure(model, test, "text")
    return checkpoints
