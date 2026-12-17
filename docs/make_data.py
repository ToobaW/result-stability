"""Turn the saved runs of the examples into the data files of the demonstration page."""

import base64
import csv
import json
import sys
from pathlib import Path

import numpy as np

from result_stability import plan, results, runner, verdict

here = Path(__file__).parent
examples = here.parent / "examples"
SHOWN = 12  # runs that the page can step through


def pack(values, kind):
    return base64.b64encode(np.ascontiguousarray(values).astype(kind).tobytes()).decode()


def place(xy, size=4000):
    xy = np.asarray(xy, float)
    xy = xy - xy.min(0)
    return np.round(xy / xy.max() * size)


def load(check_file):
    check = plan.load(examples / check_file)
    records, missing = runner.saved(check)
    if missing:
        sys.exit(f"{check_file}: {len(missing)} runs are missing. Run: result-stability run examples/{check_file}")
    judgement = verdict.judge(check, records)
    items = list(judgement.reference)
    at = {item: n for n, item in enumerate(items)}
    seeds = [r["found"] for r in records if r["change"] == "seed"]
    mask, moved = np.zeros(len(items), np.uint16), []
    for r, found in enumerate(seeds[:SHOWN]):
        away = [at[i] for i in results.moved(judgement.reference, found)]
        mask[away] |= 1 << r
        moved.append(len(away))
    by = {f.change: f for f in judgement.findings}
    sizes = [len(set(map(str, f.values()))) for f in seeds]
    data = {"n": len(items), "runs": len(seeds), "moved": moved, "groups": [min(sizes), max(sizes)],
            "held": {c: round(by[c].held, 4) for c in by if by[c].held is not None},
            "mask": pack(mask, "<u2"), "stay": pack(np.round([100 * judgement.items[i] for i in items]), "u1")}
    return data, items, judgement, seeds


def table(file):
    with open(examples / file, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def labels(kinds, xy, least):
    """A name at the middle of each kind that is large enough to be read."""
    found = []
    for kind in sorted(set(kinds) - {"International"}):
        here_ = xy[np.array([k == kind for k in kinds])]
        if len(here_) >= least:
            found.append([kind, *np.median(here_, axis=0).round().astype(int).tolist()])
    return found


def cells(check_file):
    data, items, judgement, _ = load(check_file)
    known = {r["cell"]: r for r in table("cells/known_types.csv")}
    xy = place([(float(known[i]["x"]), -float(known[i]["y"])) for i in items])
    kinds = [known[i]["type"] for i in items]
    stay = np.array([judgement.items[i] for i in items])
    by_kind = {k: [kinds.count(k), round(float(np.mean(stay[[x == k for x in kinds]] >= verdict.SAFE)), 3)] for k in sorted(set(kinds))}
    names = sorted(set(kinds))
    return data | {"xy": pack(xy, "<u2"), "labels": labels(kinds, xy, 20), "kinds": names,
                   "kind": pack([names.index(k) for k in kinds], "u1"), "by_kind": by_kind}


def network():
    data, items, judgement, seeds = load("network/check.toml")
    known = {r["id"]: r for r in table("network/organisations.csv")}
    at = {item: n for n, item in enumerate(items)}
    xy = place([(float(known[i]["x"]), float(known[i]["y"])) for i in items])
    links = [(at[r["source"]], at[r["target"]]) for r in table("network/links.csv")]
    country = [known[i]["country"] for i in items]
    main = lambda found, name: max(set(g := [str(found[i]) for i, c in zip(items, country) if c == name]), key=g.count)
    together = sum(main(f, "Portugal") == main(f, "Italy") for f in seeds)
    return data | {"xy": pack(xy, "<u2"), "links": pack(links, "<u2"), "names": [known[i]["name"] for i in items], "country": country,
                   "labels": labels(country, xy, 30), "portugal_with_italy": [int(main(judgement.reference, "Portugal") == main(judgement.reference, "Italy")), together, len(seeds)]}


def scene():
    data, items, _, _ = load("splats/check.toml")
    raw = (examples / "splats/scene.ply").read_bytes()
    points = np.frombuffer(raw, "<f4", offset=raw.index(b"end_header\n") + 11).reshape(-1, 6)[[int(i) for i in items]]
    keep = points[:, 1] > np.percentile(points[:, 1], 1)  # a few splats float far above the scene
    xyz = points[:, :3]
    middle = (np.percentile(xyz[keep], 1, axis=0) + np.percentile(xyz[keep], 99, axis=0)) / 2
    xyz = np.clip((xyz - middle) / 1.6, -1, 1) * 32000
    return data | {"xyz": pack(xyz, "<i2"), "colour": pack(np.round(points[:, 3:] * 255), "u1"), "keep": pack(keep, "u1")}


STEPS = [("Run the code again", {"again"}), ("Also change the order of rows and columns", {"again", "row order", "column order"}),
         ("Also shuffle the outcome", {"again", "row order", "column order", "shuffle"}),
         ("Also plant a difference", {"again", "row order", "column order", "shuffle", "plant"})]
NAMES = {"outcome among inputs": "Leaves the outcome among the inputs", "copies before split": "Copies rare cases before splitting the data",
         "tested on training data": "Tests a model on its training data", "split without seed": "Splits the data without setting the seed",
         "best of many": "Tests many measures, reports the best", "copied rows": "A join copied every row", "wrong standard error": "Wrong formula for the standard error",
         "rows misaligned": "Sorts one column but not the other", "missing code averaged": "Averages a code for missing values",
         "mixed units": "Mixes two units", "one-sided afterwards": "Picks a one-sided test afterwards", "corrected by rows": "Corrects far too strictly"}


def study(part="test"):
    rows = table(f"../study/{part}.csv")
    wrong, sound = ([r for r in rows if bool(r["mistake"]) == w] for w in (True, False))
    share = lambda group, use: round(sum(bool(use & set(r["found_by"].split("|"))) for r in group) / len(group), 4)
    kinds = sorted({(r["analysis"], r["mistake"]) for r in wrong})
    name = lambda a, m: NAMES.get(m) or f"Forgets a limit on rows, {'prediction' if a == 'classify' else 'comparison'}"
    by = [[name(a, m), share([r for r in wrong if (r["analysis"], r["mistake"]) == (a, m)], STEPS[-1][1])] for a, m in kinds]
    return {"tables": len({r["table"] for r in rows}), "wrong": len(wrong), "sound": len(sound),
            "steps": [[text, share(wrong, use), share(sound, use)] for text, use in STEPS], "by": sorted(by, key=lambda x: -x[1])}


if __name__ == "__main__":
    (here / "data").mkdir(exist_ok=True)
    made = {"cells": lambda: cells("cells/check_default.toml"), "cells_tutorial": lambda: cells("cells/check_tutorial.toml"), "network": network, "scene": scene, "study": study}
    for name in sys.argv[1:] or made:
        data = made[name]()
        (here / "data" / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        print(name, data if name == "study" else {k: v for k, v in data.items() if k in {"n", "runs", "moved", "groups", "held", "by_kind", "portugal_with_italy"}})
