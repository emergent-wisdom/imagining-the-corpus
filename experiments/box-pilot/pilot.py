"""CPU-only, from-scratch two-box pilot."""

import json
import platform
import sys
import time
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import boxes as B

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


class Reader(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.t = nn.Linear(B.TB.shape[1], width, bias=False)
        self.v = nn.Linear(B.VB.shape[1], width, bias=False)
        self.core = nn.GRU(width, width, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(width, width), nn.Tanh())
        self.word = nn.Linear(width, len(B.WORDS))
        self.view = nn.Linear(width, len(B.OUT))

    def forward(self, t, v, last, bank):
        # Equivalent to projecting each event's feature vector. Zero remains zero.
        inp = self.t(B.TB)[t] + self.v(bank)[v]
        h, _ = self.core(inp)
        r = self.readout(h[torch.arange(len(t)), last])
        return self.word(r), self.view(r)


def summarize(out, idx):
    # All rows for each exchange/delay family remain together. Duplicate
    # presentations and the two schedules are never treated as independent.
    return {k: x.reshape(-1, 2 * B.Z)[:, idx].mean(1, dtype=float).tolist() for k, x in out.items()}


@torch.no_grad()
def measure(model, ev, arm, save=None):
    model.eval()
    (t, v, last, w, f), bank, aux = ev.tensors(arm)
    pairs = [
        model(t[z : z + 512], v[z : z + 512], last[z : z + 512], bank)
        for z in range(0, len(t), 512)
    ]
    word, frame = [torch.cat(x).double().log_softmax(-1).numpy() for x in zip(*pairs)]
    y = w.numpy()
    goal = f.numpy()
    i = np.arange(len(t))
    match = i ^ B.BITS["request"]
    hide = i ^ B.BITS["va"]
    remote = i ^ B.BITS["vb"]
    style = i ^ B.BITS["style"]
    paraphrase = i ^ B.BITS["paraphrase"]
    logp = word[i, y]
    pred = word.argmax(1)
    odds = logp - word[i, 1 - y]
    metrics = {
        "score": logp,
        "accuracy": pred == y,
        "hidden_score": logp[hide],
        "hidden_accuracy": pred[hide] == y,
        "show": logp - logp[hide],
        "odds_gain": odds - odds[hide],
        "odds_win": odds > odds[hide],
        "other_view": logp - logp[remote],
        "other_abs": abs(logp - logp[remote]),
        "style_abs": abs(logp - logp[style]),
        "paraphrase_abs": abs(logp - logp[paraphrase]),
        "word_pair": (pred == y) & (pred[match] == y[match]),
        "both_placements": (pred == y) & (pred[i ^ B.BITS["akey"]] == y[i ^ B.BITS["akey"]]),
        "noun_mass": np.exp(word[:, :2]).sum(1),
    }
    if aux:
        pic = frame.argmax(1)
        good = pic == goal
        both = good & good[match]
        reverse = (pic == goal[match]) & (pic[match] == goal)
        assert np.all(goal != goal[match])
        metrics.update(
            frame_score=frame[i, goal],
            scene_loss_rise=frame[i, goal] - frame[match, goal],
            exact=good,
            side=(pic // 2) % 2 == (goal // 2) % 2,
            contents=pic % 2 == goal % 2,
            exact_pair=both,
            random_pair=0.5 * (both.astype(float) + reverse.astype(float)),
            side_pair=((pic // 2) % 2 == (goal // 2) % 2)
            & ((pic[match] // 2) % 2 == (goal[match] // 2) % 2),
            paraphrase_changes=(pic != pic[paraphrase]),
        )
    active = np.tile(B.CELLS[:, B.VARS.index("va")] == 1, 2)
    if save is not None:
        # Store only relevant logits for auditing. All rows are in boxes.dataset order.
        np.savez_compressed(
            save,
            logp=logp.astype("f"),
            word=pred.astype("u1"),
            other=word[i, 1 - y].astype("f"),
            frame=frame.argmax(1).astype("u1"),
            true_frame=frame[i, goal].astype("f"),
            changed=frame[match, goal].astype("f"),
        )
    model.train()
    return summarize(metrics, active)


def mean(m, name):
    return float(np.mean(m[name]))


def train(data, ev, seed, arm, steps, lr, width, part, prefix, dump=False, scale=1.0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 50001)
    model = Reader(width)
    opt = torch.optim.Adam(model.parameters(), lr=lr, foreach=False)
    (t, v, last, y, f), bank, aux = data.tensors(arm)
    start = time.monotonic()
    path = Path("runs") / (prefix + "_" + part + "_" + str(seed) + "_" + arm + ".json")
    assert not path.exists(), str(path)
    out = {
        "part": part,
        "seed": seed,
        "arm": arm,
        "grid": ev.grid,
        "lr": lr,
        "width": width,
        "parameters": sum(p.numel() for p in model.parameters()),
        "batch": 64,
        "scale": scale,
        "versions": [sys.version.split()[0], platform.machine(), torch.__version__, np.__version__],
        "hashes": {
            p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
            for p in ["boxes.py", "pilot.py"]
        },
        "checkpoints": {},
    }
    updates = len(data) // 64
    for step in range(1, max(steps) + 1):
        col = (step - 1) % updates
        if not col:
            batches = torch.randperm(len(data), generator=gen).view(updates, 64)
        ids = batches[col]
        opt.zero_grad(set_to_none=True)
        words, views = model(t[ids], v[ids], last[ids], bank)
        loss = F.cross_entropy(words, y[ids]) + float(aux) * F.cross_entropy(views, f[ids])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step in steps:
            m = measure(
                model, ev, arm, path.with_suffix(".npz") if dump and step == max(steps) else None
            )
            out["checkpoints"][step] = m
            print(
                f"{part:5} {seed:3d} {arm:13} {step:4d} | S={mean(m, 'score'):.4f} acc={mean(m, 'accuracy'):.3f} hide={mean(m, 'show'):+.3f} "
                + (f"scene_pair={mean(m, 'exact_pair'):.3f} " if aux else "")
                + f"{time.monotonic() - start:.1f}s",
                flush=True,
            )
    out["seconds"] = time.monotonic() - start
    path.write_text(json.dumps(out, allow_nan=False))
