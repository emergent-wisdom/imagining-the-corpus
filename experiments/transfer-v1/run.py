"""Run one stratum of the paired study. All paths are relative to this directory."""

from pathlib import Path
import numpy as np
import torch
import json
import csv
import copy
import time
import platform
from data import ED, T, W, source, pure_programs, mixed_programs
from model import initialized, fit, logits, Batch
from audit import check

S = json.loads(Path(__file__).with_name("settings.json").read_text())


def novelty(train, test):
    seen = {
        tuple(a + w)
        for s, t in zip(train.states.tolist(), train.words.tolist())
        for a, w in zip(s[:T], [v[2:] for v in t])
    }
    return np.array(
        [
            tuple(a + w[2:]) not in seen
            for a, w in zip(test.states[:, -2].tolist(), test.words[:, -1].tolist())
        ]
    )


def group(arm, source_ed, target_ed):
    if arm in ("text", "scratch", "scratchtext"):
        return arm
    if source_ed == 2:
        return "book"
    return "same" if source_ed == target_ed else "switch"


def assess_array(logpt, pred, ep, new):
    ok = (pred == ep.states[:, -1]).all(-1)
    lp = logpt.sum(axis=-1, dtype=float)
    results = dict(score=float(lp.mean()), exact=float(ok.mean()))
    if new is not None:
        assert new.any() and (~new).any()
        source_index = (ep.words[:, -1, 3] == W["from-B"]).astype(int)
        idx = np.arange(len(ep))
        results.update(
            paired=float((ok[::2] & ok[1::2]).mean()),
            move=float(ok[::2].mean()),
            copy=float(ok[1::2].mean()),
            move_score=float(lp[::2].mean()),
            copy_score=float(lp[1::2].mean()),
            unseen=float(ok[new].mean()),
            seen=float(ok[~new].mean()),
            src=float((pred[idx, source_index] == ep.states[idx, -1, source_index]).mean()),
            dest=float(
                (pred[idx, 1 - source_index] == ep.states[idx, -1, 1 - source_index]).mean()
            ),
            verb_response=float(
                (pred[1::2] - pred[::2] == ep.states[1::2, -1] - ep.states[::2, -1]).all(-1).mean()
            ),
            destination_stable=float(
                (pred[idx, 1 - source_index][::2] == pred[idx, 1 - source_index][1::2]).mean()
            ),
            sum_move=float((pred[::2].sum(-1) == ep.states[::2, -2].sum(-1)).mean()),
            sum_copy=float((pred[1::2].sum(-1) == ep.states[1::2, -2].sum(-1)).mean()),
        )
    return results


@torch.no_grad()
def leak_tests(model, test, style):
    # A full pass over paired examples checks the pending command cannot enter earlier steps.
    b = Batch(test, 0, style)
    x, y, v, m = b.tensors(slice(None), "full")
    out, image = model(*x)
    torch.testing.assert_close(out[::2, :-1], out[1::2, :-1], rtol=0, atol=0)
    torch.testing.assert_close(image[::2, :-1], image[1::2, :-1], rtol=0, atol=0)
    corrupted = copy.deepcopy(test)
    corrupted.states[:, -1] = 999  # would be an illegal index into the raster table
    torch.testing.assert_close(
        out[:, -1], logits(model, corrupted, 0, style, "full"), rtol=0, atol=0
    )
    for ed in (0, 1):
        a = logits(model, test, ed, style, "full", "words")
        z = logits(model, test, 1 - ed, style, "target", "history")
        torch.testing.assert_close(a, z, rtol=0, atol=0)


@torch.no_grad()
def measure(model, ep, edition, style, cond, mode, new, raw, key):
    out = logits(model, ep, edition, style, cond, mode)
    truth = torch.from_numpy(ep.states[:, -1].copy())
    logpt = out.log_softmax(-1).gather(-1, truth[:, :, None]).squeeze(-1).numpy()
    pred = out.argmax(-1).numpy()
    assert np.isfinite(logpt).all()
    if key is not None:
        raw[key + "_pred"] = pred.astype(np.uint8)
        raw[key + "_logp"] = logpt
    return assess_array(logpt, pred, ep, new)


def trial(domain, seed, outdir):
    t0 = time.monotonic()
    style = int(domain == "water")
    src = source(seed, domain, S["source_books"], S["transfers_per_book"])
    train, pure = pure_programs(seed, S["target_programs"], S["pure_control"])
    test = mixed_programs(seed, S["test_prefixes"])
    checks = check(src, train, test, style)
    assert not set(map(tuple, train.words.reshape(len(train), -1))) & set(
        map(tuple, pure.words.reshape(len(pure), -1))
    )
    new = novelty(train, test)
    checks.update(new_fraction=float(new.mean()))
    base = initialized(seed)
    leak_tests(base, test, style)
    metadata = dict(
        domain=domain,
        seed=seed,
        torch=torch.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        machine=platform.machine(),
        checks=checks,
        params=sum(v.numel() for v in base.parameters()),
        training={},
    )
    table = []
    raw = {
        "test_words": test.words.astype(np.uint8),
        "test_states": test.states.astype(np.uint8),
        "new_local_transition": new,
    }
    for arm in ("full", "target", "text", "scratch", "scratchtext"):
        cond = {"scratch": "full", "scratchtext": "text"}.get(arm, arm)
        for i in (0, 1, 2) if arm in ("full", "target") else (0,):
            pre = copy.deepcopy(base)
            if arm not in ("scratch", "scratchtext"):
                metadata["training"][arm + str(i)] = fit(
                    pre,
                    src,
                    i,
                    style,
                    cond,
                    seed,
                    "source",
                    S["source_epochs"],
                    S["source_batch"],
                    S["source_lr"],
                )
            for j in (0, 1) if cond != "text" else (0,):
                net = copy.deepcopy(pre)
                job = arm + str(i) + str(j)

                def evaluate(epoch, m, last_loss):
                    if epoch not in S["exploratory"] + [S["primary"]]:
                        return
                    modes = ["history"]
                    if epoch == S["primary"]:
                        if cond == "full":
                            modes += ["words", "last", "lag"]
                        modes += ["pure"]
                    for mode in modes:
                        row = dict(
                            domain=domain,
                            seed=seed,
                            arm=arm,
                            source=ED[i] if arm in ("full", "target") else "none",
                            target=ED[j] if cond != "text" else "none",
                            mapping=group(arm, i, j),
                            epoch=epoch,
                            mode=mode,
                        )
                        save = (
                            job + "_" + mode if epoch == S["primary"] and mode != "pure" else None
                        )
                        result = measure(
                            m,
                            pure if mode == "pure" else test,
                            j,
                            style,
                            cond,
                            "history" if mode == "pure" else mode,
                            None if mode == "pure" else new,
                            raw,
                            save,
                        )
                        row.update(result)
                        table.append(row)
                        if (
                            arm == "full"
                            and i == 0
                            and j == 0
                            and epoch == S["primary"]
                            and mode == "history"
                        ):
                            leak_tests(m, test, style)

                metadata["training"][job] = fit(
                    net,
                    train,
                    j,
                    style,
                    cond,
                    seed,
                    "program",
                    max(S["exploratory"] + [S["primary"]]),
                    S["target_batch"],
                    S["target_lr"],
                    evaluate,
                )
    metadata["seconds"] = time.monotonic() - t0
    basepath = outdir / (domain + "-" + str(seed))
    np.savez_compressed(str(basepath) + ".npz", **raw)
    with basepath.with_suffix(".json").open("w") as f:
        json.dump(metadata, f, indent=2, allow_nan=False)
    tmp = basepath.with_suffix(".csv.part")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    tmp.replace(basepath.with_suffix(".csv"))
    print(
        domain,
        seed,
        "complete",
        len(table),
        "summaries",
        round(time.monotonic() - t0, 2),
        "seconds",
        flush=True,
    )
