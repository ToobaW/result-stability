"""Put mistakes into analyses of real public tables and count how many the check finds.

    python study/run.py get                download the tables
    python study/run.py development        the fifth of the tables that was used to build the study
    python study/run.py test               all other tables, used once, after the rules were fixed
    python study/run.py summary            the numbers for docs/STUDY.md
"""

import csv
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from analyses import MISTAKES, SOUND, analysis

from result_stability import plan, runner, verdict

here = Path(__file__).parent
tables = here / "tables"
SOURCE = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/"
CHECKS = ["again", "row order", "column order", "seed", "leave out", "last digits", "shuffle", "plant"]


def get():
    tables.mkdir(exist_ok=True)
    index = pd.read_csv(SOURCE + "datasets.csv")
    index = index[(index.n_binary >= 1) & (index.n_numeric >= 4) & index.Rows.between(40, 2000) & (index.Cols <= 60)]

    def one(row):
        file = tables / f"{row.Package}__{row.Item}.csv".replace("/", "_")
        if not file.exists():
            try:
                urllib.request.urlretrieve(SOURCE + urllib.parse.quote(f"csv/{row.Package}/{row.Item}.csv"), file)
            except OSError:
                return
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(one, index.itertuples()))
    print(len(list(tables.glob("*.csv"))), "tables")


def prepare(file):
    """Turn a raw table into the layout of analyses.py, by fixed rules. None if it does not fit."""
    raw = pd.read_csv(file, low_memory=False, encoding_errors="replace")
    raw = raw.drop(columns=[c for c in raw if c.lower() in {"rownames", "id", "x", "unnamed: 0"}])
    two = [c for c in raw if raw[c].nunique() == 2 and raw[c].notna().mean() > 0.9]
    many = [c for c in raw if pd.api.types.is_numeric_dtype(raw[c]) and raw[c].nunique() >= 15 and raw[c].notna().mean() > 0.9
            and not pd.api.types.is_bool_dtype(raw[c]) and raw[c].nunique() < len(raw) * 1.01][:8]
    many = [c for c in many if not (raw[c].dropna().is_monotonic_increasing and raw[c].is_unique)]  # row numbers
    if not two or len(many) < 4:
        return None
    use = raw[[two[0], *many]].dropna()
    outcome = (use[two[0]].astype(str) == sorted(use[two[0]].astype(str).unique())[-1]).astype(int) if len(use) else use
    if not 40 <= len(use) <= 1000 or min(outcome.sum(), len(use) - outcome.sum()) < 15:
        return None
    g = np.random.default_rng(zlib.crc32(file.name.encode()))
    out = pd.DataFrame({f"x{i}": use[c].astype(float).to_numpy() for i, c in enumerate(many)})
    if (np.subtract(*np.percentile(out["x0"], [75, 25])) <= 0) or (out == -999).any().any():
        return None
    out.insert(0, "outcome", outcome.to_numpy())
    out.insert(0, "id", np.arange(len(out)))
    out["unit"] = "C"
    return out.iloc[g.permutation(len(out))]


def chosen(part):
    seen, files = set(), []
    for file in sorted(tables.glob("*.csv")):
        table = prepare(file)
        if table is None:
            continue
        # Many tables are in several packages, so the same numbers count once.
        key = hashlib.md5(np.sort(table["x0"].to_numpy().round(4)).tobytes()).hexdigest()
        if key not in seen:
            seen.add(key)
            files.append(file)
    return [f for f in files if (zlib.crc32(f.stem.encode()) % 5 == 0) == (part == "development")]


def spoil(table, mistake, g):
    """Mistakes in reading the data need data in which they can be made."""
    table = table.copy()
    if mistake == "missing code averaged":
        table.loc[g.random(len(table)) < 0.05, "x0"] = -999
    if mistake == "mixed units":
        some = g.random(len(table)) < 0.2
        table["unit"] = np.where(some, "F", "C")
        table["x0"] = np.where(some, table["x0"] * 1.8 + 32, table["x0"])
    return table


def check(file, kind, mistake, data_of=None):
    """Run the check on one analysis of one table."""
    work = Path(tempfile.mkdtemp(prefix="study", dir="/dev/shm" if Path("/dev/shm").is_dir() else None))
    try:
        table = spoil(prepare(file), data_of or mistake, np.random.default_rng(zlib.crc32(file.stem.encode())))
        table.to_csv(work / "data.csv", index=False)
        seed = "" if kind == "compare" else "{seed}"
        rule = 'conclusion = "< 0.05"' if kind == "compare" else "chance = 0.5"
        (work / "check.toml").write_text(
            f'command = "analysis {{input}} {{output}} {seed}"\ninput = "data.csv"\nruns = 100\nchanges = {json.dumps(CHECKS)}\n'
            f'[result]\nkind = "number"\nvalue = "value"\n{rule}\n[data]\noutcome = "outcome"\nmeasure = "x0"\n')
        loaded = plan.load(work / "check.toml")
        judgement = verdict.judge(loaded, runner.run(loaded, call=analysis(kind, mistake)))
        return {"table": file.stem, "rows": len(table), "analysis": kind, "mistake": mistake or "", "data": data_of or mistake or "",
                "found_by": "|".join(f.change for f in judgement.problems), "said": " ".join(f.text for f in judgement.problems)}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def one_table(file):
    rows = [check(file, kind, None) for kind in SOUND]
    rows += [check(file, "compare", None, data_of=m) for m in ("missing code averaged", "mixed units")]
    return rows + [check(file, kind, m) for kind in MISTAKES for m in MISTAKES[kind]]


def study(part):
    files = chosen(part)
    print(len(files), "tables", flush=True)
    with Pool() as pool, open(here / f"{part}.csv", "w", encoding="utf-8", newline="") as out:
        writer = None
        for n, rows in enumerate(pool.imap(one_table, files), 1):
            writer = writer or csv.DictWriter(out, rows[0], lineterminator="\n")
            if n == 1:
                writer.writeheader()
            writer.writerows(rows)
            out.flush()
            if n % 10 == 0:
                print(n, flush=True)


def interval(frame, rounds=2000):
    """Share of checks with a hit, with a 95% interval that treats each table as one unit."""
    per = frame.groupby("table").hit.agg(["sum", "count"]).to_numpy()
    g = np.random.default_rng(0)
    draws = per[g.integers(0, len(per), (rounds, len(per)))].sum(1)
    low, high = np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])
    return f"{100 * frame.hit.mean():.1f}% ({100 * low:.1f} to {100 * high:.1f})"


def summary(part="test"):
    data = pd.read_csv(here / f"{part}.csv", keep_default_na=False)
    data["hit"] = data.found_by != ""
    wrong, sound = data[data.mistake != ""], data[data.mistake == ""]
    print(f"{data.table.nunique()} tables, {len(wrong)} analyses with a mistake, {len(sound)} sound analyses\n")
    print("Found:", interval(wrong), "\nFalse alarms:", interval(sound), "\n")
    for (kind, mistake), group in wrong.groupby(["analysis", "mistake"]):
        print(f"| {mistake} | {kind} | {interval(group)} |")
    print("\nFalse alarms by analysis and by check")
    print(sound.groupby(["analysis", "data"]).hit.agg(["mean", "sum", "count"]).round(3))
    print(sound.found_by[sound.hit].value_counts())
    print("\nWhat each set of checks finds")
    for name, use in (("run it again", {"again"}), ("+ order of rows and columns", {"again", "row order", "column order"}),
                      ("+ shuffled outcome", {"again", "row order", "column order", "shuffle"}), ("+ planted difference", set(CHECKS))):
        both = [frame.assign(hit=[bool(use & set(f.split("|"))) for f in frame.found_by]) for frame in (wrong, sound)]
        print(f"| {name} | {interval(both[0])} | {interval(both[1])} |")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "get":
        get()
    elif step in {"development", "test"}:
        study(step)
    elif step == "summary":
        summary(*sys.argv[2:])
    else:
        print(__doc__)
