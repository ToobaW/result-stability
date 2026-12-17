"""Read what an analysis found, and measure how far one result is from another."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import kendalltau


class ResultError(Exception):
    """The analysis ran, but its result cannot be read."""


def _rows(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    delimiter = max(",\t;", key=text.split("\n", 1)[0].count)
    return list(csv.DictReader(io.StringIO(text), delimiter=delimiter))


def _number(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ResultError(f'"{name}" is not a number: {value!r}') from None
    if not np.isfinite(number):
        raise ResultError(f'"{name}" is not a finite number: {value!r}')
    return number


def read(path, spec, order=None, names=None):
    """Return a number, or a dict from item to group or score.

    order: which original row each row of the changed input came from.
    names: new name -> original name, when the items were renamed.
    """
    path, names = Path(path), names or {}
    if not path.is_file():
        raise ResultError("it wrote no result file")
    if path.suffix == ".npy":
        values = np.load(path)
        order = range(len(values)) if order is None else order
        if values.ndim != 1 or len(values) != len(order):
            raise ResultError(f"it wrote {values.shape} values for {len(order)} rows")
        return dict(zip((int(i) for i in order), values.tolist()))
    if spec["kind"] == "number":
        if path.suffix == ".json":
            found = json.loads(path.read_text(encoding="utf-8"))
        else:
            rows = _rows(path)
            found = rows[0] if rows else {}
        if spec["value"] not in found:
            raise ResultError(f'it wrote no "{spec["value"]}"')
        return _number(found[spec["value"]], spec["value"])
    item, value = spec["item"], spec[{"groups": "group", "labels": "label"}.get(spec["kind"], "score")]
    rows = _rows(path)
    if not rows or item not in rows[0] or value not in rows[0]:
        raise ResultError(f'the result needs the columns "{item}" and "{value}"')
    found = {}
    for row in rows:
        name = names.get(row[item], row[item])
        if name in found:
            raise ResultError(f'"{name}" is in the result twice')
        found[name] = row[value] if spec["kind"] in {"groups", "labels"} else _number(row[value], value)
    return found


def holds(conclusion, value):
    """Does a conclusion such as "< 0.05" hold for this value?"""
    sign, limit = re.match(r"\s*(<=|>=|<|>)\s*(.+?)\s*$", conclusion).groups()
    limit = float(limit)
    return {"<": value < limit, ">": value > limit, "<=": value <= limit, ">=": value >= limit}[sign]


def match_groups(reference, other):
    """Pair up the groups of two results so that as many items as possible agree.

    Group names carry no meaning: "3" in one run can be "5" in the next.
    Returns the paired name for each group of `other` (None for a group that is new).
    """
    shared = [item for item in reference if item in other]
    left = sorted({str(reference[i]) for i in shared})
    right = sorted({str(other[i]) for i in shared})
    rows, columns = {g: n for n, g in enumerate(left)}, {g: n for n, g in enumerate(right)}
    table = np.zeros((len(left), len(right)), dtype=np.int64)
    np.add.at(table, ([rows[str(reference[i])] for i in shared], [columns[str(other[i])] for i in shared]), 1)
    pairs = {right[c]: left[r] for r, c in zip(*linear_sum_assignment(-table)) if table[r, c]}
    return {name: pairs.get(name) for name in right}


def moved(reference, other, labels=False):
    """The items that are in another group, or have another label, than in the reference result."""
    if labels:  # a label means the same in every run, so nothing has to be paired
        return {i for i in reference if i in other and str(other[i]) != str(reference[i])}
    pairs = match_groups(reference, other)
    return {i for i in reference if i in other and pairs[str(other[i])] != str(reference[i])}


def adjusted_rand(reference, other):
    """Agreement between two groupings: 1 is the same, 0 is what chance would give."""
    shared = [i for i in reference if i in other]
    left, a = np.unique([str(reference[i]) for i in shared], return_inverse=True)
    right, b = np.unique([str(other[i]) for i in shared], return_inverse=True)
    table = np.zeros((len(left), len(right)))
    np.add.at(table, (a, b), 1)
    pairs = lambda counts: (counts * (counts - 1) / 2).sum()
    both, rows, columns, every = pairs(table), pairs(table.sum(1)), pairs(table.sum(0)), pairs(np.array([len(shared)]))
    chance = rows * columns / every if every else 0
    best = (rows + columns) / 2
    return 1.0 if best == chance else float((both - chance) / (best - chance))


def kappa(one, two):
    """Cohen's kappa for two arrays of labels: 1 is full agreement, 0 is what chance would give."""
    names, codes = np.unique(np.concatenate([one, two]), return_inverse=True)
    a, b = codes[:len(one)], codes[len(one):]
    same = np.mean(a == b)
    chance = (np.bincount(a, minlength=len(names)) / len(a)) @ (np.bincount(b, minlength=len(names)) / len(b))
    return 1.0 if chance == 1 else float((same - chance) / (1 - chance))


def compare_with_people(file, spec, reference, runs):
    """How well labels agree with those of people, and how well the people agree with each other."""
    rows, coders = _rows(file), spec["coders"]
    missing = [c for c in [spec["item"], *coders] if not rows or c not in rows[0]]
    if missing:
        raise ResultError(f'{Path(file).name} has no column "{missing[0]}"')
    rows = [r for r in rows if r[spec["item"]] in reference and all(r[c] for c in coders)]
    if len(rows) < 10:
        raise ResultError(f"{Path(file).name} has labels for only {len(rows)} of the items; at least 10 are needed")
    items = [r[spec["item"]] for r in rows]
    people = np.array([[r[c] for r in rows] for c in coders])
    ours = np.array([str(reference[i]) for i in items])
    with_people = lambda labels, pick=slice(None): float(np.mean([kappa(labels[pick], p[pick]) for p in people]))
    rng = np.random.default_rng(0)
    spread = [with_people(ours, rng.integers(0, len(items), len(items))) for _ in range(1000)]
    pairs = [(a, b) for a in range(len(coders)) for b in range(a)]
    every = [with_people(np.array([str(r.get(i, "")) for i in items])) for r in runs]
    agreed = (people == people[0]).all(axis=0)  # items that all people give the same label
    by_label = [{"label": str(name), "items": int(n), "same": float(np.mean(ours[agreed & (people[0] == name)] == name))}
                for name, n in zip(*np.unique(people[0][agreed], return_counts=True))]
    return {"items": len(items), "coders": len(coders), "kappa": with_people(ours), "interval": [float(v) for v in np.percentile(spread, [2.5, 97.5])],
            "between_people": float(np.mean([kappa(people[a], people[b]) for a, b in pairs])) if pairs else None,
            "runs": [min(every), max(every)] if every else None, "by_label": sorted(by_label, key=lambda r: r["same"])}


def ranked(scores, better):
    """Items from best to worst. Equal scores keep the order of the names."""
    sign = -1 if better == "higher" else 1
    return sorted(scores, key=lambda item: (sign * scores[item], str(item)))


def difference(spec, reference, other):
    """How far a result is from the reference: 0 means the same."""
    if spec["kind"] == "number":
        size = abs(other - reference)
        return 0.0 if size <= spec["tolerance"] * max(abs(reference), 1e-12) else size
    if spec["kind"] in {"groups", "labels"}:
        shared = sum(i in other for i in reference)
        if not shared:
            raise ResultError("it has no items in common with the first run")
        return len(moved(reference, other, spec["kind"] == "labels")) / shared
    shared = [i for i in reference if i in other]
    if len(shared) < 2:
        raise ResultError("it has fewer than two items in common with the first run")
    tau = kendalltau([reference[i] for i in shared], [other[i] for i in shared]).statistic
    return 0.0 if not np.isfinite(tau) or tau > 1 - 1e-12 else (1 - tau) / 2


def conclusion(spec, reference, other):
    """Is the conclusion the same as in the first run? None when no conclusion was given."""
    if spec["kind"] == "number":
        if "conclusion" not in spec:
            return None
        return bool(holds(spec["conclusion"], other) == holds(spec["conclusion"], reference))
    if spec["kind"] == "ranking":
        return ranked(reference, spec["better"])[0] == ranked(other, spec["better"])[0]
    return None
