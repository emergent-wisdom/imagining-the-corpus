"""An explicitly exploratory crossing of the two follow-ups on the same edge blocks."""

from pathlib import Path
from unittest.mock import patch
import copy
import json
import platform
import time
import numpy as np
import torch
import learner
from learner import initialize, fit, Inputs, save_scores
from lessons import lessons, Episodes
from new_questions import different, Exposed, carry
from edge_render import Render, draws, picture_set, ids_for
from audit import check
from run import digest, leak_tests


class NewBook(Render, Exposed):
    """Render supplies the pixels. Exposed supplies the two exclusive areas."""

    pass


def trial(seed, folder):
    start = time.monotonic()
    parent = json.loads(Path("edges", f"edge-{seed}.json").read_text())
    src, tr, ev, hold, edges = lessons("gp", seed)
    validation = check(src, tr, ev, hold, edges)
    initial = initialize(seed)
    fresh = initialize(seed + 200000)
    held = Episodes(ev.rows[hold], ev.domain, ev.seen[hold], ev.book[hold], ev.mix, ev.words[hold])
    leak_tests(initial, held)
    sx, tx = draws(seed, src, tr)
    alt = different(src)
    last = torch.from_numpy(held.y[:, -1].copy())
    raw = dict(
        test_words=held.words.astype(np.uint8),
        test_states=held.rows.astype(np.uint8),
        test_answers=held.y.astype(np.uint8),
        source_shift=sx.astype(np.uint8),
        target_shift=tx.astype(np.uint8),
    )
    meta = dict(
        direction="cross",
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
        source_matches=[],
    )
    lookup = torch.from_numpy(picture_set()[1]).float()
    with patch.object(learner, "raster", return_value=lookup):
        for view in ("anchor", "circle"):

            def adapt(pre, task, source, ta, sa):
                name = f"{view}_{task}_{source}_{ta}"
                assert name not in meta["losses"]
                z = carry(pre, initial, fresh, "scratch" if task == "scratch" else "reset")
                meta["losses"][name] = fit(z, Render(tr, view, tx), ta, 0, "full", seed, "target")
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
                        questions=task,
                        source=source,
                        source_axis=sa,
                        target_axis=ta,
                        n_offsets=len(runs),
                        epoch=8,
                    )
                )

            for task, cls in [("same", Render), ("new", NewBook)]:
                book = cls(src, view, sx)
                assert np.array_equal(book.y, src.y if task == "same" else alt.y)
                assert np.array_equal(book.images(2), Render(src, view, sx).images(2))
                for sa in (0, 1, 2, None):
                    pre = copy.deepcopy(initial)
                    text = sa is None
                    key = f"{view}_{task}_pre_{sa}"
                    loss = fit(
                        pre, book, 0 if text else sa, 0, "text" if text else "full", seed, "source"
                    )
                    meta["losses"][key] = loss
                    if task == "same":
                        oldkey = "source_text" if text else f"{view}_pre_{sa}"
                        assert loss == parent["losses"][oldkey]
                        meta["source_matches"].append([key, oldkey])
                    for ta in (0, 1):
                        name = (
                            "text"
                            if text
                            else "mixed"
                            if sa == 2
                            else "shared"
                            if sa == ta
                            else "rotated"
                        )
                        adapt(pre, task, name, ta, sa)
            for ta in (0, 1):
                adapt(initial, "scratch", "none", ta, None)
    assert (
        len(meta["runs"]) == 36 and len(meta["losses"]) == 52 and len(meta["source_matches"]) == 8
    )
    assert len(raw) == 77
    stem = folder / f"cross-{seed}"
    temp = stem.with_suffix(".partial.npz")
    np.savez_compressed(temp, **raw)
    temp.replace(stem.with_suffix(".npz"))
    meta["raw_sha256"] = digest(stem.with_suffix(".npz"))
    meta["seconds"] = time.monotonic() - start
    temp = stem.with_suffix(".partial.json")
    temp.write_text(json.dumps(meta, indent=2, allow_nan=False))
    temp.replace(stem.with_suffix(".json"))
    print("cross", seed, "complete", round(meta["seconds"], 1), "seconds", flush=True)
