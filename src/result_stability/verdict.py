"""Turn the results of all runs into findings that a researcher can act on."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binomtest, fisher_exact, mannwhitneyu, ttest_1samp

from . import results
from .plan import CHANGES, LITTLE, NEVER, NOTHING, SOMETHING, CheckError

DOUBT = 0.01  # a problem is reported only when chance would explain it less than once in 100 checks
SAFE = 0.9    # "stable" means: the same in at least 9 of 10 runs


@dataclass
class Finding:
    change: str
    level: str            # ok, note or problem
    text: str
    runs: int
    values: list = field(default_factory=list)      # numbers that were found, or distances from the first run
    held: float | None = None                       # share of runs with the same conclusion

    @property
    def group(self):
        return CHANGES[self.change][0]


@dataclass
class Judgement:
    reference: object
    findings: list
    headline: str
    items: dict           # groups only: item -> share of runs in which it kept its group
    groups: list          # groups only: one dict per group of the first run
    agreement: float | None
    basis: str | None     # the change that items, groups and agreement are based on
    people: dict | None = None  # labels only: agreement with people

    @property
    def problems(self):
        return [f for f in self.findings if f.level == "problem"]


def percent(share):
    """A share as text that never rounds an exception away: 99.97% is not 100%."""
    if 0 < share < 0.01:
        return "under 1%"
    if 0.99 < share < 1:
        return "over 99%"
    return f"{100 * share:.0f}%"


def number(value):
    return f"{value:.3g}" if abs(value) < 1000 else f"{value:,.0f}"


def _larger(values, floor):
    """Is the effect larger than plain randomness? Returns the chance of seeing this if it is not."""
    if len(set(values)) == 1 and set(values) == set(floor):
        return 1.0
    return float(mannwhitneyu(values, floor, alternative="greater").pvalue)


def _never(check, change, found, failed, distances, floor):
    """Changes that must not matter."""
    n = len(found) + len(failed)
    if failed:
        return Finding(change, "problem", f"The analysis failed in {len(failed)} of {n} runs: {failed[0]['note']}", n, distances)
    hits = sum(d > 0 for d in distances)
    if not hits:
        return Finding(change, "ok", f"No effect in {n} of {n} runs.", n, distances)
    if change == "again":
        return Finding(change, "problem", f"The result changed in {hits} of {n} runs although nothing else did. "
                       "The seed does not control everything that is random.", n, distances)
    if floor and _larger(distances, floor) >= DOUBT:
        return Finding(change, "note", f"The result changed in {hits} of {n} runs, but no more than it does "
                       "with another random seed.", n, distances)
    return Finding(change, "problem", f"The result changed in {hits} of {n} runs. It depends on something that "
                   "should not matter, so look for a mistake here.", n, distances)


def _little(check, change, found, failed, distances, reference, kept):
    """Changes that should matter little."""
    spec, n = check.result, len(found) + len(failed)
    lost = f" The analysis failed in {len(failed)} more." if failed else ""
    if not found:
        return Finding(change, "problem", f"The analysis failed in all {n} runs: {failed[0]['note']}", n)
    if not any(distances) and not failed:
        return Finding(change, "ok", f"No effect in {n} of {n} runs.", n, found if spec["kind"] == "number" else distances, 1.0)
    if spec["kind"] in {"groups", "labels"}:
        share = sum(k >= SAFE for k in kept.values()) / len(kept)
        counts = [len({*map(str, r.values())}) for r in found]
        size = f"{min(counts)}" if min(counts) == max(counts) else f"{min(counts)} to {max(counts)}"
        word = spec["kind"][:-1]
        more = f" The runs gave {size} groups." if word == "group" else ""
        return Finding(change, "ok" if share >= SAFE else "note",
                       f"{percent(share)} of the items kept their {word} in at least 9 of 10 runs.{more}{lost}", n, distances, share)
    held = [results.conclusion(spec, reference, r) for r in found]
    if spec["kind"] == "ranking":
        share, first = sum(held) / len(held), results.ranked(reference, spec["better"])[0]
        others = Counter(results.ranked(r, spec["better"])[0] for r in found)
        others.pop(first, None)
        rest = f" In most of the others it was {others.most_common(1)[0][0]}." if others else ""
        return Finding(change, "ok" if share >= SAFE else "note",
                       f"{first} stayed first in {sum(held)} of {len(held)} runs.{rest}{lost}", n, distances, share)
    span = f"Values from {number(min(found))} to {number(max(found))}; the first run gave {number(reference)}."
    if held[0] is None:
        same = not any(distances)
        return Finding(change, "ok" if same else "note", "No effect." if same else span + lost, n, found)
    share = sum(held) / len(held)
    return Finding(change, "ok" if share >= SAFE else "note",
                   f"The conclusion held in {sum(held)} of {len(held)} runs. {span}{lost}", n, found, share)


def _choices(check, change, records, reference):
    """Other choices that a careful researcher could have made. Each one is run once."""
    spec, parts, distances, close = check.result, [], [], True
    for record in records:
        name, value = record["choice"]
        what = f"{name} = {value}"
        if record["status"] == "failed":
            parts.append(f"with {what} the analysis failed: {record['note']}")
            close = False
            continue
        distance = results.difference(spec, reference, record["found"])
        distances.append(distance)
        if spec["kind"] in {"groups", "labels"}:
            parts.append(f"with {what}, {percent(distance)} of the items got another {spec['kind'][:-1]}")
            close &= distance <= 1 - SAFE
        elif spec["kind"] == "ranking":
            first = results.ranked(record["found"], spec["better"])[0]
            parts.append(f"with {what}, {first} comes first")
            close &= bool(results.conclusion(spec, reference, record["found"]))
        else:
            parts.append(f"with {what} it is {number(record['found'])}")
            same = results.conclusion(spec, reference, record["found"])
            close &= distance == 0 if same is None else same
    first = f" The first run gave {number(reference)}." if spec["kind"] == "number" else ""
    text = "; ".join(parts) + "." + first
    values = [r["found"] for r in records if r["status"] == "done"] if spec["kind"] == "number" else distances
    return Finding(change, "ok" if close else "note", text[0].upper() + text[1:], len(records), values)


def _nothing(check, change, found, failed, reference):
    """Shuffled data, where a sound analysis finds nothing."""
    spec, n = check.result, len(found)
    if not found:
        return Finding(change, "problem", f"The analysis failed in all {len(failed)} runs: {failed[0]['note']}", len(failed))
    if "chance" not in spec:
        limit = float(spec["conclusion"].strip().lstrip("<= "))
        hits = sum(results.holds(spec["conclusion"], v) for v in found)
        wrong = binomtest(hits, n, limit, alternative="greater").pvalue < DOUBT
        text = f"It still found an effect in {hits} of {n} shuffled data sets. About {limit * n:.0f} are expected by chance."
        return Finding(change, "problem" if wrong else "ok", text, n, found, hits / n)
    up = 1 if spec["better"] == "higher" else -1
    gains = up * (np.array(found) - spec["chance"])
    real, excess = up * (reference - spec["chance"]), float(gains.mean())
    unlucky = ttest_1samp(gains, 0, alternative="greater").pvalue if gains.std() else (0.0 if excess > 0 else 1.0)
    wrong = unlucky < DOUBT and excess > 0.1 * max(real, 0)
    text = (f"On shuffled data it scored {number(float(np.mean(found)))} on average, where chance is "
            f"{number(spec['chance'])}. The real data gave {number(reference)}.")
    return Finding(change, "problem" if wrong else "ok", text, n, found)


def _something(check, change, records):
    """Data with a planted difference, compared with a plain rank test on the same data."""
    limit = check.result["conclusion"]
    done = [r for r in records if r["status"] == "done"]
    n = len(records)
    if not done:
        return Finding(change, "problem", f"The analysis failed in all {n} runs: {records[0]['note']}", n)
    found = [r["found"] for r in done]
    ours, plain = (sum(results.holds(limit, v) for v in values) for values in (found, [r["plain"] for r in done]))
    n = len(done)
    unlucky = fisher_exact([[plain, n - plain], [ours, n - ours]], alternative="greater").pvalue
    weak = plain >= n / 2 and ours < plain / 2 and unlucky < DOUBT
    text = f"It found the planted difference in {ours} of {n} data sets. A plain rank test found it in {plain}."
    if plain < n / 2 and not weak:
        text += " These data are too few to show such a difference reliably."
    return Finding(change, "problem" if weak else "note" if plain < n / 2 else "ok", text, n, found, ours / n)


def judge(check, records):
    by = defaultdict(list)
    for record in records:
        by[record["change"]].append(record)
    if not by["reference"]:
        raise CheckError("The first run is missing.")
    first = by["reference"][0]
    if first["status"] == "failed":
        raise CheckError(f"The analysis does not work on the unchanged input: {first['note']}")
    spec, reference = check.result, first["found"]

    done = {c: [r["found"] for r in by[c] if r["status"] == "done"] for c in by}
    failed = {c: [r for r in by[c] if r["status"] == "failed"] for c in by}
    distances = {c: [results.difference(spec, reference, f) for f in done[c]] for c in done if c not in {"shuffle", "plant"}}
    kept, labels = {}, spec["kind"] == "labels"
    if spec["kind"] in {"groups", "labels"}:
        for change in set(done) - {"reference", "copy"}:
            seen, same = Counter(), Counter()
            for found in done[change]:
                away = results.moved(reference, found, labels)
                present = [i for i in reference if i in found]
                seen.update(present)
                same.update(i for i in present if i not in away)
            kept[change] = {i: same[i] / seen[i] for i in reference if seen[i]}

    repeats = not any(distances.get("again", []))
    faithful = not any(distances.get("copy", [])) and not failed.get("copy")
    # How much the result moves by chance alone: with another seed or, without a seed, when nothing changes.
    floor = next((distances[c] for c in ("seed", "again") if any(distances.get(c, []))), [])
    findings = []
    for change in check.changes:
        records_here = by.get(change, [])
        if not records_here:
            continue
        if all(r["status"] == "skipped" for r in records_here):
            check.skipped[change] = records_here[0]["note"]
            continue
        group = CHANGES[change][0]
        if change in {"row order", "column order", "names"} and repeats and not faithful:
            findings.append(Finding(change, "note", "Not judged: writing the input file again, with the same content, "
                                    "already changed the result. Check how the analysis reads the file.", len(records_here)))
        elif group == NEVER:
            findings.append(_never(check, change, done[change], failed[change], distances[change], floor))
        elif change == "choices":
            findings.append(_choices(check, change, records_here, reference))
        elif group == LITTLE:
            findings.append(_little(check, change, done[change], failed[change], distances[change], reference, kept.get(change, {})))
        elif group == NOTHING:
            findings.append(_nothing(check, change, done[change], failed[change], reference))
        elif group == SOMETHING:
            findings.append(_something(check, change, records_here))

    # Describe the result by the first of these changes that had an effect.
    ways = [c for c in ("seed", "leave out", "row order", "last digits") if done.get(c) and c in check.changes]
    basis = next((c for c in ways if any(distances[c])), ways[0] if ways else None)
    groups, agreement = [], None
    if spec["kind"] in {"groups", "labels"} and basis:
        agreement = None if labels else float(np.mean([results.adjusted_rand(reference, f) for f in done[basis]]))
        groups = _by_group(reference, done[basis], kept[basis], labels)
    people = None
    if "people" in spec:
        people = results.compare_with_people(check.path.parent / spec["people"], spec, reference, done.get("seed") or done.get("again", []))
    return Judgement(reference, findings, _headline(spec, findings, basis), kept.get(basis, {}), groups, agreement, basis, people)


def _by_group(reference, runs, kept, labels=False):
    """For each group of the first run: its size, how stable it is, and where its items go."""
    members, goes = defaultdict(list), defaultdict(Counter)
    for item, group in reference.items():
        members[str(group)].append(item)
    for found in runs:
        pairs = {str(g): str(g) for g in found.values()} if labels else results.match_groups(reference, found)
        for item in results.moved(reference, found, labels):
            goes[str(reference[item])][pairs[str(found[item])] or "a new group"] += 1
    rows = [{"group": g, "size": len(items), "stable": sum(kept.get(i, 0) >= SAFE for i in items) / len(items),
             "mean": float(np.mean([kept.get(i, 0) for i in items])),
             "goes": goes[g].most_common(1)[0][0] if goes[g] else None} for g, items in members.items()]
    return sorted(rows, key=lambda r: (r["mean"], r["group"]))


def _headline(spec, findings, basis):
    problems = [f for f in findings if f.level == "problem"]
    if any(f.change == "shuffle" for f in problems):
        return "The analysis finds something even when there is nothing to find."
    if any(f.change == "plant" for f in problems):
        return "The analysis misses a clear difference that a simple test finds."
    if problems:
        return "The result depends on something that should not matter."
    main = next((f for f in findings if f.change == basis), None)
    if main is None or main.text.startswith("No effect"):
        return "None of the changes had an effect."
    cause = {"seed": "another random seed", "leave out": "a few rows left out",
             "row order": "the rows in another order", "last digits": "numbers changed in the last digits"}[basis]
    if spec["kind"] == "groups":
        return f"{percent(main.held)} of the items stay in their group with {cause}."
    if spec["kind"] == "labels":
        return f"{percent(main.held)} of the items keep their label with {cause}."
    if main.held is None:
        return "The result does not change." if main.level == "ok" else f"The result changes with {cause}."
    what = "The same item comes first" if spec["kind"] == "ranking" else "The conclusion holds"
    return f"{what} in {percent(main.held)} of runs with {cause}."
