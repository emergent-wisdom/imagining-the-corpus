"""Paired CPU fits. Prints completion status only."""

from pathlib import Path
import copy
import time
import json
import platform
import hashlib
import numpy as np
import torch
from lessons import lessons
from audit import check
from learner import initialize, Inputs, fit, predict, save_scores


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def variants():
    # The target uses the same fixed drawing for all its questions.
    for neg in (0, 1):
        for axis in (0, 1, 2):
            yield "full", axis, neg, [(a, n, "full") for n in (0, 1) for a in (0, 1)]
    for axis in (0, 1, 2):
        yield "targets", axis, 0, [(a, 0, "targets") for a in (0, 1)]
    for axis in (0, 1):
        yield "numbers", axis, 0, [(axis, 0, "numbers")]
    yield "text", 0, 0, [(0, 0, "text"), (0, 0, "full"), (1, 0, "full")]
    yield "none", 0, 0, [(0, 0, "full"), (1, 0, "full")]


@torch.no_grad()
def leak_tests(net, ev):
    net.eval()
    for ax, neg in [(0, 0), (1, 1)]:
        inp = Inputs(ev, ax, neg, "full")
        y, z = net(*inp.take(slice(0, 32)))
        # Every four endings share the exact same history up to the final change.
        for arr in [y, z]:
            for i in [1, 2, 3]:
                torch.testing.assert_close(arr[::4, :2], arr[i::4, :2], rtol=0, atol=0)
        broken = copy.deepcopy(ev)
        broken.rows[:, -1] = 999999
        again = Inputs(broken, ax, neg, "full")
        for left, r in zip(inp.take(slice(None)), again.take(slice(None))):
            torch.testing.assert_close(left, r, rtol=0, atol=0)
        t = Inputs(ev, ax, neg, "hidden")
        u = Inputs(ev, 1 - ax, 1 - neg, "targets")
        torch.testing.assert_close(predict(net, t), predict(net, u), rtol=0, atol=0)
        assert not t.mask.any() and not u.mask.any()


def exercise(direction, seed, outdir):
    t0 = time.monotonic()
    src, tr, ev, new, edges = lessons(direction, seed)
    validation = check(src, tr, ev, new, edges)
    initial = initialize(seed)
    leak_tests(initial, ev)
    meta = dict(
        direction=direction,
        seed=seed,
        torch=torch.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        machine=platform.machine(),
        params=sum(p.numel() for p in initial.parameters()),
        edges=edges,
        mixed_books=src.mix.tolist(),
        checks=validation,
        losses={},
        runs=[],
    )
    raw = dict(
        test_words=ev.words.astype(np.uint8),
        test_states=ev.rows.astype(np.uint8),
        test_answers=ev.y.astype(np.uint8),
        unseen=new,
    )
    inputs = {}
    last = torch.from_numpy(ev.y[:, -1].copy())

    def evaluate(net, epoch, mode):
        key = job + "_" + mode + "_" + str(epoch)
        ik = (ta, tn, mode) if mode in ("full", "numbers") else ("empty",)
        if ik not in inputs:
            inputs[ik] = Inputs(ev, ta, tn, mode)
        save_scores(net, inputs[ik], last, raw, key)
        meta["runs"].append(
            dict(
                key=key,
                source=sm,
                source_axis=sa,
                source_neg=sn,
                target=tm,
                target_axis=ta,
                target_neg=tn,
                mode=mode,
                epoch=epoch,
            )
        )

    for sm, sa, sn, targets in variants():
        prep = copy.deepcopy(initial)
        name = f"{sm}{sa}{sn}"
        if sm != "none":
            meta["losses"][name] = fit(prep, src, sa, sn, sm, seed, "source")
        for ta, tn, tm in targets:
            job = f"{name}_{tm}{ta}{tn}"
            net = copy.deepcopy(prep)
            ordinary = sm == tm == "full" and sn == tn == 0

            def callback(ep, learner):
                if ep == 2 and ordinary:
                    evaluate(learner, ep, "full")

            meta["losses"][job] = fit(net, tr, ta, tn, tm, seed, "target", callback)
            if job == "full00_full00":
                leak_tests(net, ev)
            evaluate(net, 8, tm)
            if ordinary:
                evaluate(net, 8, "hidden")
    assert len(meta["runs"]) == 49 and len(meta["losses"]) == 49
    assert len(raw) == 102
    stem = outdir / f"{direction}-{seed}"
    temp = stem.with_suffix(".partial.npz")
    np.savez_compressed(temp, **raw)
    temp.replace(stem.with_suffix(".npz"))
    meta["raw_sha256"] = digest(stem.with_suffix(".npz"))
    meta["seconds"] = time.monotonic() - t0
    temp = stem.with_suffix(".partial.json")
    temp.write_text(json.dumps(meta, indent=2, allow_nan=False))
    temp.replace(stem.with_suffix(".json"))
    print(direction, seed, "complete", round(meta["seconds"], 1), "seconds", flush=True)
