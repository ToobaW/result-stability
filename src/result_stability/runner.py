"""Run the analysis once for every planned change and save each result."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from . import plan, results
from .tables import TableError, read_table

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

PLANTED = 1.0  # size of the planted difference, in spreads of the measure


def change_input(check, run, table, record):
    """Return the changed table, the original row of each row, and new name -> old name.

    The table is None when this change does nothing to this input.
    """
    rng = np.random.default_rng([zlib.crc32(run.change.encode()), run.number, check.seed])
    rows = np.arange(len(table))
    if run.change == "copy":
        return table, rows, {}
    if run.change == "row order":
        order = rng.permutation(len(table))
        return table.take(order), order, {}
    if run.change == "column order":
        return table.mix_columns(rng), rows, {}
    if run.change == "names":
        changed, names = table.rename(check.data["names"], rng)
        return changed, rows, names
    if run.change == "leave out":
        drop = max(1, round(check.data["leave_out"] * len(table)))
        keep = np.sort(rng.permutation(len(table))[drop:])
        return table.take(keep), keep, {}
    if run.change == "last digits":
        exact = {*check.data["names"], check.data.get("outcome"), check.data.get("unit")}
        return table.nudge(check.data["noise"], rng, exact), rows, {}
    if run.change == "shuffle":
        return table.shuffle(check.data["outcome"], check.data.get("unit"), rng), rows, {}
    if run.change == "plant":
        changed, record["plain"] = table.plant(check.data["outcome"], check.data.get("unit"), check.data["measure"], PLANTED, rng)
        return changed, rows, {}
    raise ValueError(run.change)


def _do(check, run, table, mark, retry, call=None, stop=lambda: False):
    """Do one run. Failures are results too, so they are recorded rather than raised."""
    if stop():
        return None
    folder = check.folder / run.key
    record_file = folder / "run.json"
    if record_file.is_file():
        record = json.loads(record_file.read_text(encoding="utf-8"))
        if record.get("fingerprint") == mark and not (retry and record["status"] == "failed"):
            return record
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    record = {"key": run.key, "change": run.change, "number": run.number, "seed": run.seed,
              "fingerprint": mark, "status": "done", "found": None, "note": ""}
    if run.choice:
        record["choice"] = list(run.choice)
    source, order, names = check.input, None, {}
    started = time.perf_counter()
    try:
        if run.change not in {"reference", "again", "seed", "threads", "environment", "choices"}:
            changed, order, names = change_input(check, run, table, record)
            if changed is None:
                record |= {"status": "skipped", "note": "the input has nothing that this change applies to"}
                return record
            source = folder / f"input{check.input.suffix}"
            changed.write(source)
        output = folder / check.output_name
        if call:
            call(str(source), str(output), run.seed)
            record["found"] = _plain(results.read(output, check.result, order, names))
            return record
        places = {"input": str(source), "output": str(output), "seed": str(run.seed), "folder": str(folder)}
        places |= {name: str(values[0]) for name, values in check.choices.items()}
        if run.choice:
            places[run.choice[0]] = str(run.choice[1])
        command = []
        for word in plan.words(check.command):
            for name, value in places.items():
                word = word.replace("{" + name + "}", value)
            command.append(word)
        env = os.environ | run.env | (dict.fromkeys(THREADS, str(run.threads)) if run.threads else {})
        done = subprocess.run(command, cwd=check.path.parent, env=env, capture_output=True, text=True,
                              errors="replace", timeout=check.timeout)
        (folder / "log.txt").write_text(done.stdout + done.stderr, encoding="utf-8")
        if done.returncode:
            last = [line for line in done.stderr.splitlines() if line.strip()][-1:]
            record |= {"status": "failed", "note": last[0][:300] if last else f"exit code {done.returncode}"}
        else:
            record["found"] = _plain(results.read(output, check.result, order, names))
    except subprocess.TimeoutExpired:
        record |= {"status": "failed", "note": f"it was still running after {check.timeout:g} seconds"}
    except (results.ResultError, TableError, OSError, ValueError) as error:
        record |= {"status": "failed", "note": str(error)[:300]}
    finally:
        record["seconds"] = round(time.perf_counter() - started, 3)
        if source is not check.input and source is not None:
            source.unlink(missing_ok=True)  # the plan can always make it again
        record_file.write_text(json.dumps(record), encoding="utf-8")
    return record


def _plain(found):
    return found if isinstance(found, float) else {str(k): v for k, v in found.items()}


def cores():
    """Processor cores that this program may use. On a cluster that is fewer than the machine has."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 2


def part_of(runs, part):
    """The share of the runs that task `i` of `n` does. Costs are spread evenly."""
    if part is None:
        return runs
    i, n = part
    return runs[i - 1::n]


def run(check, part=None, jobs=1, retry=False, progress=lambda done, total, record: None, call=None,
        stop=lambda: False):
    """Do the planned runs that are not saved yet, and return their records in plan order.

    With call, a Python function call(input, output, seed) runs in place of the command.
    When stop() becomes true, no new run is started. The runs that are done stay saved.
    """
    mark, todo = check.fingerprint(), part_of(check.plan(), part)
    table = read_table(check.input) if check.input else None
    records = {}
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        waiting = {pool.submit(_do, check, item, table, mark, retry, call, stop): item for item in todo}
        for future in as_completed(waiting):
            record = future.result()
            if record is None:
                continue
            records[record["key"]] = record
            progress(len(records), len(todo), record)
    return [records[item.key] for item in todo if item.key in records]


def saved(check):
    """Records of all planned runs that are already on disk, and the keys of those that are missing."""
    mark, found, missing = check.fingerprint(), [], []
    for item in check.plan():
        file = check.folder / item.key / "run.json"
        record = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
        if record.get("fingerprint") == mark:
            found.append(record)
        else:
            missing.append(item.key)
    return found, missing
