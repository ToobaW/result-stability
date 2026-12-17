"""Twenty small analyses, each in a sound version and in a version with one well-known mistake.

    python cases.py CASE sound|wrong INPUT OUTPUT --seed SEED
"""

import argparse
import csv
import json
from math import exp, lgamma, log, log1p

import numpy as np

CASES = {}


def case(title, make, value="value", **settings):
    def keep(function):
        CASES[function.__name__] = {"title": title, "make": make, "run": function, "value": value, **settings}
        return function
    return keep


# Small statistics and data helpers. Each run is a new process, and importing SciPy takes longer
# than these analyses, so the two distributions are written out here and tested against SciPy.

def beta_share(a, b, x):
    """The regularised incomplete beta function, by its continued fraction."""
    if x <= 0 or x >= 1:
        return float(x >= 1)
    if x > (a + 1) / (a + b + 2):
        return 1 - beta_share(b, a, 1 - x)
    c, d = 1.0, 1 / (1 - (a + b) * x / (a + 1))
    total = d
    for m in range(1, 500):
        for step in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                     -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 / (1 + step * d)
            c = 1 + step / c
            total *= c * d
        if abs(c * d - 1) < 1e-14:
            break
    return total * exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log1p(-x)) / a


def t_two_sided(t, df):
    return beta_share(df / 2, 0.5, df / (df + t * t))


def f_upper(f, d1, d2):
    return beta_share(d2 / 2, d1 / 2, d2 / (d2 + d1 * f))


def welch(a, b):
    """p-value of Welch's t-test."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    return float(t_two_sided((a.mean() - b.mean()) / np.sqrt(va + vb), df))


def slope_p(x, y):
    """p-value of a straight-line fit."""
    r = np.corrcoef(x, y)[0, 1]
    return float(t_two_sided(r * np.sqrt((len(x) - 2) / (1 - r**2)), len(x) - 2))


def column(rows, name, kind=float):
    return np.array([kind(r[name]) for r in rows])


def table(rows, start):
    """All columns whose name starts with `start`, in the order of their names."""
    names = sorted(n for n in rows[0] if n.startswith(start))
    return np.array([[float(r[n]) for n in names] for r in rows])


def in_order(rows, *keys):
    """Rows sorted by a key, so that the sound versions do not depend on the order in the file."""
    return sorted(rows, key=lambda r: tuple(r[k] for k in keys))


def folds(n, k, seed):
    return np.random.default_rng(seed).permutation(n) % k


def nearest_mean(train_x, train_y, test_x):
    means = [train_x[train_y == c].mean(0) for c in (0, 1)]
    return (((test_x - means[1]) ** 2).sum(1) < ((test_x - means[0]) ** 2).sum(1)).astype(int)


def nearest_row(train_x, train_y, test_x):
    return train_y[((test_x[:, None] - train_x[None]) ** 2).sum(2).argmin(1)]


def balanced(truth, guess):
    return float(np.mean([(guess[truth == c] == c).mean() for c in (0, 1)]))


def two_arms(g, n=60, effect=0.8):
    return [{"id": f"s{i:03d}", "arm": "AB"[i % 2], "x": f"{g.normal(effect * (i % 2)):.5f}"} for i in g.permutation(n)]


# Prediction

def genes_data(g):
    return [{"id": f"s{i:02d}", "ill": i % 2, **{f"gene{j:03d}": f"{g.normal(0.5 * (i % 2) * (j < 5)):.4f}" for j in range(300)}} for i in g.permutation(50)]


@case("Chooses the best genes before splitting into training and test data", genes_data, outcome="ill", chance=0.5)
def genes_before_split(rows, seed, wrong):
    rows = in_order(rows, "id")
    x, y, fold = table(rows, "gene"), column(rows, "ill", int), folds(len(rows), 5, seed)
    best = lambda x, y: np.argsort(-abs(x[y == 1].mean(0) - x[y == 0].mean(0)) / x.std(0))[:10]
    guess, chosen = np.zeros(len(y), int), best(x, y)
    for k in range(5):
        train = fold != k
        use = chosen if wrong else best(x[train], y[train])
        guess[~train] = nearest_mean(x[train][:, use], y[train], x[~train][:, use])
    return balanced(y, guess)


def rare_data(g):
    return [{"id": f"s{i:03d}", "ill": int(i < 20), **{f"x{j}": f"{g.normal(0.7 * (i < 20)):.4f}" for j in range(4)}} for i in g.permutation(100)]


@case("Copies rare cases before splitting, so copies end up on both sides", rare_data, outcome="ill", chance=0.5)
def copies_before_split(rows, seed, wrong):
    rows = in_order(rows, "id")
    x, y, g = table(rows, "x"), column(rows, "ill", int), np.random.default_rng(seed)

    def level(x, y):
        rare = np.flatnonzero(y == 1)
        more = np.r_[np.arange(len(y)), g.choice(rare, (y == 0).sum() - len(rare))]
        return x[more], y[more]

    if wrong:
        x, y = level(x, y)
    fold, guess = folds(len(y), 5, seed), np.zeros(len(y), int)
    for k in range(5):
        train = fold != k
        tx, ty = (x[train], y[train]) if wrong else level(x[train], y[train])
        guess[~train] = nearest_row(tx, ty, x[~train])
    return balanced(y, guess)


def patients_data(g):
    rows = []
    for p in range(24):
        own = g.normal(0.4 * (p % 2), 1, 4)
        rows += [{"patient": f"p{p:02d}", "scan": s, "ill": p % 2, **{f"x{j}": f"{own[j] + g.normal(0, 0.4):.4f}" for j in range(4)}} for s in range(8)]
    return [rows[i] for i in g.permutation(len(rows))]


@case("Puts scans of one patient in both training and test data", patients_data, outcome="ill", unit="patient", chance=0.5)
def same_patient_both_sides(rows, seed, wrong):
    rows = in_order(rows, "patient", "scan")
    x, y, who = table(rows, "x"), column(rows, "ill", int), column(rows, "patient", str)
    people = np.unique(who)
    fold = folds(len(rows), 6, seed) if wrong else folds(len(people), 6, seed)[np.searchsorted(people, who)]
    guess = np.zeros(len(y), int)
    for k in range(6):
        guess[fold == k] = nearest_row(x[fold != k], y[fold != k], x[fold == k])
    return balanced(y, guess)


def leak_data(g):
    return [{"id": f"s{i:02d}", "ill": i % 2, **{f"x{j}": f"{g.normal(0.5 * (i % 2)):.4f}" for j in range(5)}} for i in g.permutation(60)]


@case("Leaves the outcome among the inputs of the model", leak_data, outcome="ill", chance=0.5)
def outcome_among_inputs(rows, seed, wrong):
    rows = in_order(rows, "id")
    x, y, fold = table(rows, "x"), column(rows, "ill", int), folds(len(rows), 5, seed)
    if wrong:
        x = np.c_[x, 10 * y]
    guess = np.zeros(len(y), int)
    for k in range(5):
        guess[fold == k] = nearest_mean(x[fold != k], y[fold != k], x[fold == k])
    return balanced(y, guess)


@case("Splits the data at random without setting the seed", leak_data)
def split_without_seed(rows, seed, wrong):
    rows = in_order(rows, "id")
    x, y = table(rows, "x"), column(rows, "ill", int)
    test = folds(len(rows), 3, None if wrong else seed) == 0
    return balanced(y[test], nearest_mean(x[~test], y[~test], x[test]))


def days_data(g):
    level, rows = 0.0, []
    for day in range(150):
        level = 0.6 * level + g.normal()
        rows.append({"day": day, "admissions": f"{20 + level:.4f}"})
    return rows


@case("Predicts a day with an average that includes that day", days_data, outcome="admissions", chance=0)
def looks_into_the_future(rows, seed, wrong):
    y = column(sorted(rows, key=lambda r: int(r["day"])), "admissions")
    past = np.array([y[i - 1:i + 2].mean() if wrong else y[i - 3:i].mean() for i in range(3, len(y) - 1)])
    return float(np.corrcoef(past, y[3:-1])[0, 1])


# Statistical tests

def cells_data(g):
    rows = []
    for p in range(16):
        own = g.normal()
        rows += [{"patient": f"p{p:02d}", "cell": c, "arm": "AB"[p % 2], "x": f"{own + g.normal():.4f}"} for c in range(40)]
    return rows


@case("Counts cells as if each were a separate patient", cells_data, outcome="arm", unit="patient", conclusion="< 0.05")
def cells_as_patients(rows, seed, wrong):
    if wrong:
        return welch(*([float(r["x"]) for r in rows if r["arm"] == a] for a in "AB"))
    means, arm = {}, {r["patient"]: r["arm"] for r in rows}
    for r in rows:
        means.setdefault(r["patient"], []).append(float(r["x"]))
    return welch(*([np.mean(v) for p, v in means.items() if arm[p] == a] for a in "AB"))


def visits_data(g):
    rows = []
    for p in range(40):
        age = f"{g.normal(50, 10):.1f}"
        rows += [{"patient": f"p{p:02d}", "visit": v, "arm": "AB"[p % 2], "age": age} for v in range(g.integers(3, 7))]
    return rows


@case("Uses a joined table in which each patient appears once per visit", visits_data, outcome="arm", unit="patient", conclusion="< 0.05")
def join_copies_rows(rows, seed, wrong):
    if not wrong:
        rows = list({r["patient"]: r for r in rows}.values())
    return welch(*([float(r["age"]) for r in rows if r["arm"] == a] for a in "AB"))


def outcomes_data(g):
    return [{"id": f"s{i:02d}", "arm": "AB"[i % 2], **{f"y{j:02d}": f"{g.normal():.4f}" for j in range(30)}} for i in range(60)]


@case("Tests 30 outcomes and reports the smallest p-value as it is", outcomes_data, outcome="arm", conclusion="< 0.05")
def many_outcomes(rows, seed, wrong):
    y, arm = table(rows, "y"), column(rows, "arm", str)
    smallest = min(welch(y[arm == "A", j], y[arm == "B", j]) for j in range(y.shape[1]))
    return smallest if wrong else min(1.0, smallest * y.shape[1])


@case("Divides by n instead of the square root of n in the standard error", lambda g: two_arms(g, effect=0.3), outcome="arm", conclusion="< 0.05")
def wrong_standard_error(rows, seed, wrong):
    a, b = (np.array([float(r["x"]) for r in rows if r["arm"] == arm]) for arm in "AB")
    if not wrong:
        return welch(a, b)
    error = np.sqrt((a.std(ddof=1) / len(a)) ** 2 + (b.std(ddof=1) / len(b)) ** 2)
    return float(t_two_sided((a.mean() - b.mean()) / error, len(a) + len(b) - 2))


@case("Chooses a one-sided test after seeing the direction", lambda g: two_arms(g, effect=0.4), outcome="arm", conclusion="< 0.05")
def one_sided_afterwards(rows, seed, wrong):
    p = welch(*([float(r["x"]) for r in rows if r["arm"] == a] for a in "AB"))
    return p / 2 if wrong else p


def pairs_data(g):
    rows = []
    for p in range(30):
        own = g.normal(0, 2)
        rows += [{"person": f"p{p:02d}", "before": f"{own + g.normal(0, 0.5):.4f}", "after": f"{own + 0.4 + g.normal(0, 0.5):.4f}"}]
    return rows


@case("Compares before and after as if they were different people", pairs_data, conclusion="< 0.05")
def pairs_ignored(rows, seed, wrong):
    before, after = column(rows, "before"), column(rows, "after")
    if wrong:
        return welch(before, after)
    d = after - before
    return float(t_two_sided(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))), len(d) - 1))


# Reading and arranging data

def linked_data(g):
    x = g.normal(size=80)
    return [{"id": f"s{i:02d}", "x": f"{x[i]:.4f}", "y": f"{0.7 * x[i] + g.normal():.4f}"} for i in g.permutation(80)]


@case("Sorts one column but not the other, so rows no longer match", linked_data, names=["id"])
def rows_no_longer_match(rows, seed, wrong):
    y = column(in_order(rows, "y") if wrong else rows, "y")
    return float(np.corrcoef(column(rows, "x"), y)[0, 1])


@case("Still has the limit of 30 rows that was used to try out the code", lambda g: two_arms(g, 200), names=["id"])
def forgotten_limit(rows, seed, wrong):
    rows = rows[:30] if wrong else rows
    return float(np.mean([float(r["x"]) for r in rows if r["arm"] == "B"]) - np.mean([float(r["x"]) for r in rows if r["arm"] == "A"]))


def regions_data(g):
    names = ["Uusimaa", "Pirkanmaa", "Lapland", "Kainuu", "Satakunta", "Savo"]
    own = g.normal(0, 0.6, len(names))
    return [{"id": f"s{i:03d}", "region": names[i % 6], "x": f"{own[i % 6] + g.normal():.4f}"} for i in range(150)]


@case("Turns region names into numbers and treats them as a scale", regions_data, names=["region"])
def names_as_numbers(rows, seed, wrong):
    where, y = column(rows, "region", str), column(rows, "x")
    names = np.unique(where)
    if wrong:
        return slope_p(np.searchsorted(names, where), y)
    between = sum((where == n).sum() * (y[where == n].mean() - y.mean()) ** 2 for n in names) / (len(names) - 1)
    within = sum(((y[where == n] - y[where == n].mean()) ** 2).sum() for n in names) / (len(y) - len(names))
    return float(f_upper(between / within, len(names) - 1, len(y) - len(names)))


@case("Takes the first item of an unordered set as the reference", regions_data)
def order_of_a_set(rows, seed, wrong):
    where, y = column(rows, "region", str), column(rows, "x")
    first = next(iter({r["region"] for r in rows})) if wrong else "Uusimaa"
    return float(y[where != first].mean() - y[where == first].mean())


def dose_data(g):
    return [{"id": f"s{i:02d}", "dose": [5, 10, 50, 100][i % 4], "x": f"{0.35 * (i % 4) + g.normal():.4f}"} for i in range(80)]


@case("Sorts the doses 5, 10, 50 and 100 as text", dose_data, conclusion="< 0.05")
def numbers_sorted_as_text(rows, seed, wrong):
    doses = sorted({r["dose"] for r in rows}, key=str if wrong else float)
    return slope_p([doses.index(r["dose"]) for r in rows], column(rows, "x"))


def gaps_data(g):
    return [{"id": f"s{i:02d}", "arm": "AB"[i % 2], "x": "-999" if g.random() < 0.08 else f"{g.normal(50 + 6 * (i % 2), 8):.2f}"} for i in range(80)]


@case("Averages the code -999 that stands for a missing value", gaps_data, outcome="arm", conclusion="< 0.05")
def missing_code_averaged(rows, seed, wrong):
    rows = rows if wrong else [r for r in rows if float(r["x"]) != -999]
    return welch(*([float(r["x"]) for r in rows if r["arm"] == a] for a in "AB"))


def units_data(g):
    rows = []
    for i in range(80):
        c = g.normal(37 + 0.5 * (i % 2), 0.6)
        rows.append({"id": f"s{i:02d}", "arm": "AB"[i % 2], "unit": "F" if i % 5 == 0 else "C", "temperature": f"{c * 9 / 5 + 32 if i % 5 == 0 else c:.2f}"})
    return rows


@case("Mixes temperatures in Celsius and Fahrenheit", units_data, outcome="arm", conclusion="< 0.05")
def mixed_units(rows, seed, wrong):
    value = lambda r: float(r["temperature"]) if wrong or r["unit"] == "C" else (float(r["temperature"]) - 32) * 5 / 9
    return welch(*([value(r) for r in rows if r["arm"] == a] for a in "AB"))


def points_data(g):
    centres = g.uniform(-6, 6, (7, 2))
    return [{"id": f"s{i:03d}", "x": f"{centres[i % 7, 0] + g.normal():.4f}", "y": f"{centres[i % 7, 1] + g.normal():.4f}"} for i in range(350)]


@case("Trusts a single random start of k-means", points_data, groups=True)
def single_start(rows, seed, wrong):
    rows = in_order(rows, "id")
    x, g, best = np.c_[column(rows, "x"), column(rows, "y")], np.random.default_rng(seed), None
    for _ in range(1 if wrong else 100):
        middle = x[g.choice(len(x), 7, replace=False)]
        for _ in range(60):
            near = ((x[:, None] - middle[None]) ** 2).sum(2).argmin(1)
            middle = np.array([x[near == k].mean(0) if (near == k).any() else middle[k] for k in range(7)])
        cost = ((x - middle[near]) ** 2).sum()
        if best is None or cost < best[0]:
            best = cost, near
    return {r["id"]: int(k) for r, k in zip(rows, best[1])}


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("case", choices=CASES)
    args.add_argument("version", choices=["sound", "wrong"])
    args.add_argument("input")
    args.add_argument("output")
    args.add_argument("--seed", type=int, default=0)
    args = args.parse_args()
    with open(args.input, encoding="utf-8") as file:
        found = CASES[args.case]["run"](list(csv.DictReader(file)), args.seed, args.version == "wrong")
    with open(args.output, "w", encoding="utf-8") as out:
        if isinstance(found, dict):
            out.write("id,group\n" + "".join(f"{k},{v}\n" for k, v in found.items()))
        else:
            json.dump({"value": found}, out)
