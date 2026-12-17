"""Sound analyses of a real table, and the same analyses with one mistake put in.

The statistics and the models come from SciPy and scikit-learn. Every table has the columns
id, outcome (0 or 1), unit (C or F), x0 (the measure) and up to seven more measures x1, x2, ...
"""

import csv
import json

import numpy as np
from scipy.stats import t as t_distribution
from scipy.stats import ttest_ind
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier


def load(path):
    with open(path, encoding="utf-8") as file:
        rows = sorted(csv.DictReader(file), key=lambda r: int(r["id"]))
    return rows


def split(values, outcome):
    return values[outcome == 0], values[outcome == 1]


def compare(path, mistake):
    """p-value for a difference in x0 between the two outcome groups (Welch's t-test)."""
    with open(path, encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if mistake == "row limit":
        rows = rows[:30]
    x, y = np.array([float(r["x0"]) for r in rows]), np.array([int(r["outcome"]) for r in rows])
    unit = np.array([r["unit"] for r in rows])
    if mistake != "mixed units":
        x = np.where((unit == "F") & (x != -999), (x - 32) / 1.8, x)
    if mistake != "missing code averaged":
        x, y = x[x != -999], y[x != -999]
    if mistake == "rows misaligned":
        x = np.sort(x)
    if mistake == "copied rows":
        x, y = np.tile(x, 3), np.tile(y, 3)
    if min((y == 0).sum(), (y == 1).sum()) < 2:
        return 1.0
    a, b = split(x, y)
    if mistake == "wrong standard error":
        error = np.hypot(a.std(ddof=1) / len(a), b.std(ddof=1) / len(b))
        return float(2 * t_distribution.sf(abs(a.mean() - b.mean()) / error, len(x) - 2))
    p = float(ttest_ind(a, b, equal_var=False).pvalue)
    if mistake == "one-sided afterwards":
        return p / 2
    if mistake == "corrected by rows":
        return min(1.0, p * len(x))
    if mistake == "best of many":
        others = [n for n in rows[0] if n.startswith("x") and n != "x0"]
        tables = [np.array([float(r[n]) for r in rows]) for n in others]
        y = np.array([int(r["outcome"]) for r in rows])
        return min([p, *(float(ttest_ind(*split(v, y), equal_var=False).pvalue) for v in tables)])
    return p


def classify(path, seed, mistake):
    """Balanced accuracy of a prediction of the outcome, in five-fold cross-validation."""
    rows = load(path)
    if mistake == "row limit":
        with open(path, encoding="utf-8") as file:
            rows = list(csv.DictReader(file))[:40]
    names = sorted(n for n in rows[0] if n.startswith("x") and n != "x0")
    x, y = np.array([[float(r[n]) for n in names] for r in rows]), np.array([int(r["outcome"]) for r in rows])
    x = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1)
    g = np.random.default_rng(None if mistake == "split without seed" else seed)
    if mistake == "outcome among inputs":
        x = np.c_[x, 5 * y]
    if mistake == "copies before split":
        few = np.flatnonzero(y == int((y == 1).sum() < (y == 0).sum()))
        extra = g.choice(few, 3 * len(few))
        x, y = np.r_[x, x[extra]], np.r_[y, y[extra]]
    fold, guess = g.permutation(len(y)) % 5, np.zeros(len(y), int)
    for k in range(5):
        train = fold != k
        if mistake == "tested on training data":
            train = np.ones(len(y), bool)
        model = KNeighborsClassifier(1) if mistake in {"copies before split", "tested on training data"} else GaussianNB(priors=[0.5, 0.5])
        if len(set(y[train])) < 2:
            return 0.5
        guess[fold == k] = model.fit(x[train], y[train]).predict(x[fold == k])
    return float(np.mean([(guess[y == c] == c).mean() if (y == c).any() else 0.5 for c in (0, 1)]))


def classify_nearest(path, seed, mistake):
    """The sound partner of the two mistakes that are made with a nearest-neighbour model."""
    rows = load(path)
    names = sorted(n for n in rows[0] if n.startswith("x") and n != "x0")
    x, y = np.array([[float(r[n]) for n in names] for r in rows]), np.array([int(r["outcome"]) for r in rows])
    x = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1)
    fold, guess = np.random.default_rng(seed).permutation(len(y)) % 5, np.zeros(len(y), int)
    for k in range(5):
        guess[fold == k] = KNeighborsClassifier(1).fit(x[fold != k], y[fold != k]).predict(x[fold == k])
    return float(np.mean([(guess[y == c] == c).mean() for c in (0, 1)]))


SOUND = {"compare": compare, "classify": classify, "nearest": classify_nearest}
MISTAKES = {
    "compare": ["copied rows", "wrong standard error", "best of many", "one-sided afterwards", "corrected by rows",
                "row limit", "rows misaligned", "missing code averaged", "mixed units"],
    "classify": ["outcome among inputs", "copies before split", "tested on training data", "split without seed", "row limit"],
}


def analysis(kind, mistake):
    """A function (input, output, seed) that writes its result, as the check expects."""
    def call(source, output, seed):
        value = compare(source, mistake) if kind == "compare" else SOUND[kind](source, seed, mistake)
        with open(output, "w", encoding="utf-8") as out:
            json.dump({"value": value}, out)
    return call
