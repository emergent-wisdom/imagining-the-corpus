"""Direct geometry-to-probability experiments varying edge position and channel access."""

import copy
import json
import platform
import time
from unittest.mock import patch
import torch
import numpy as np
from run import digest, leak_tests
from audit import check
from lessons import lessons, Episodes
from edge_render import VIEWS, Render, picture_set, draws, ids_for
import learner
from learner import initialize, fit, Inputs, save_scores

START = 111001


def trial(seed, folder):
    start = time.monotonic()
    src, tr, ev, hold, edges = lessons("gp", seed)
    validation = check(src, tr, ev, hold, edges)
    initial = initialize(seed)
    held = Episodes(ev.rows[hold], ev.domain, ev.seen[hold], ev.book[hold], ev.mix, ev.words[hold])
    assert len(held) == 1024
    leak_tests(initial, held)
    sx, tx = draws(seed, src, tr)
    last = torch.from_numpy(held.y[:, -1].copy())
    raw = dict(
        test_words=held.words.astype(np.uint8),
        test_states=held.rows.astype(np.uint8),
        test_answers=held.y.astype(np.uint8),
        source_shift=sx.astype(np.uint8),
        target_shift=tx.astype(np.uint8),
    )
    meta = dict(
        direction="edge",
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
    # Change the raster lookup only, keeping the learner and loss fixed.
    lookup = torch.from_numpy(picture_set()[1]).float()
    reference = learner.raster()
    with patch.object(learner, "raster", return_value=lookup):
        for axis in (0, 1, 2):
            assert torch.equal(
                reference[src.images(axis)], lookup[Render(src, "anchor", sx).images(axis)]
            )
        words = copy.deepcopy(initial)
        meta["losses"]["source_text"] = fit(
            words, Render(src, "anchor", sx), 0, 0, "text", seed, "source"
        )
        for view in VIEWS:

            def target(model, source, ta, sa):
                name = f"{view}_{source}_{ta}"
                assert name not in meta["losses"]
                z = copy.deepcopy(model)
                target_book = Render(tr, view, tx)
                meta["losses"][name] = fit(z, target_book, ta, 0, "full", seed, "target")
                runs = []
                for i in ids_for(view):
                    inp = Inputs(Render(held, view, i), ta, 0, "full")
                    r = {}
                    save_scores(z, inp, last, r, name)
                    runs.append(r)
                for k in runs[0]:
                    raw[k] = np.stack([r[k] for r in runs])
                meta["runs"].append(
                    dict(
                        key=name,
                        view=view,
                        source=source,
                        source_axis=sa,
                        target_axis=ta,
                        n_offsets=len(runs),
                        epoch=8,
                    )
                )

            for sa in (0, 1, 2):
                net = copy.deepcopy(initial)
                meta["losses"][f"{view}_pre_{sa}"] = fit(
                    net, Render(src, view, sx), sa, 0, "full", seed, "source"
                )
                for ta in (0, 1):
                    target(net, "mixed" if sa == 2 else "shared" if sa == ta else "rotated", ta, sa)
            for ta in (0, 1):
                target(words, "text", ta, None)
                if view == "anchor":
                    net = copy.deepcopy(initial)
                    half = Render(src, view, sx, half=ta)
                    assert np.array_equal(
                        half.images(ta)[half.seen], Render(src, view, sx).images(2)[half.seen]
                    )
                    meta["losses"][f"half_pre_{ta}"] = fit(net, half, ta, 0, "full", seed, "source")
                    target(net, "half", ta, ta)
    assert len(meta["runs"]) == 26 and len(meta["losses"]) == 38
    assert len(raw) == 57
    stem = folder / f"edge-{seed}"
    temp = stem.with_suffix(".partial.npz")
    np.savez_compressed(temp, **raw)
    temp.replace(stem.with_suffix(".npz"))
    meta["raw_sha256"] = digest(stem.with_suffix(".npz"))
    meta["seconds"] = time.monotonic() - start
    temp = stem.with_suffix(".partial.json")
    temp.write_text(json.dumps(meta, indent=2, allow_nan=False))
    temp.replace(stem.with_suffix(".json"))
    print("edge", seed, "complete", round(meta["seconds"], 1), "seconds", flush=True)
