"""Read a check file and work out which runs to do."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

NEVER = "must not matter"
LITTLE = "should matter little"
NOTHING = "nothing to find"
SOMETHING = "something to find"

#: name -> (group, what it does, in words that follow "we ...")
CHANGES = {
    "again": (NEVER, "ran it again and changed nothing"),
    "row order": (NEVER, "put the rows of the input in another order"),
    "column order": (NEVER, "put the columns of the input in another order"),
    "names": (NEVER, "gave the items new names"),
    "threads": (NEVER, "used another number of processor threads"),
    "environment": (NEVER, "used another time zone, language setting and hash seed"),
    "seed": (LITTLE, "used another random seed"),
    "leave out": (LITTLE, "left out a few rows at random"),
    "last digits": (LITTLE, "changed measured numbers in the last digits"),
    "choices": (LITTLE, "made another reasonable choice, one at a time"),
    "shuffle": (NOTHING, "shuffled the outcome, so there was nothing left to find"),
    "plant": (SOMETHING, "shuffled the outcome and then added a clear difference that should be found"),
}

PLACES = [("Pacific/Auckland", "C"), ("America/New_York", "C.UTF-8"), ("UTC", "C"), ("Asia/Karachi", "C.UTF-8")]


FEW = 20  # runs for changes whose effect, if there is one, shows up in almost every run


class CheckError(Exception):
    """The check file has a mistake that the user can fix."""


def words(command):
    """Split a command into words. On Windows, backslashes are part of a path."""
    if os.name != "nt":
        return shlex.split(command)
    return [w[1:-1] if len(w) > 1 and w[0] == w[-1] == '"' else w for w in shlex.split(command, posix=False)]


@dataclass(frozen=True)
class Run:
    change: str
    number: int
    seed: int
    threads: int | None = None
    env: dict = field(default_factory=dict, hash=False)
    choice: tuple = ()  # the name and value of the one setting that differs from the first run

    @property
    def key(self):
        return f"{self.change.replace(' ', '-')}-{self.number:04d}"


@dataclass
class Check:
    path: Path
    title: str
    command: str
    input: Path | None
    seed: int
    runs: int
    timeout: float
    result: dict
    data: dict
    changes: list
    skipped: dict
    map: dict | None
    choices: dict = field(default_factory=dict)

    @property
    def folder(self):
        return self.path.with_name(self.path.stem + "_runs")

    @property
    def output_name(self):
        return self.result.get("file") or ("result.json" if self.result["kind"] == "number" else "result.csv")

    def plan(self):
        """Every run, the reference run first. The same check file always gives the same plan."""
        runs = [Run("reference", 0, self.seed)]
        if self.input:
            runs.append(Run("copy", 0, self.seed))
        for change in self.changes:
            if change == "again":
                runs += [Run(change, i, self.seed) for i in range(1, 6)]
            elif change == "threads":
                # always the same numbers: the machines of a cluster must agree on the plan
                runs += [Run(change, n, self.seed, threads=n) for n in (1, 2, 4)]
            elif change == "environment":
                runs += [Run(change, i, self.seed, env={"TZ": zone, "LC_ALL": language, "PYTHONHASHSEED": str(i)})
                         for i, (zone, language) in enumerate(PLACES, 1)]
            elif change == "choices":
                others = [(name, value) for name, values in self.choices.items() for value in values[1:]]
                runs += [Run(change, i, self.seed, choice=other) for i, other in enumerate(others, 1)]
            elif change == "seed":
                runs += [Run(change, i, self.seed + i) for i in range(1, self.runs + 1)]
            else:
                many = self.runs if change in {"leave out", "shuffle", "plant"} else min(FEW, self.runs)
                runs += [Run(change, i, self.seed) for i in range(1, many + 1)]
        return runs

    def fingerprint(self):
        """Changes when the command, its scripts, the input or the result settings change."""
        digest = hashlib.sha256()
        digest.update(json.dumps([self.command, self.seed, self.result, self.data], sort_keys=True).encode())
        files = [self.path.parent / word for word in words(self.command)]
        if self.choices:
            digest.update(json.dumps(self.choices, sort_keys=True).encode())
            files += [self.path.parent / str(value) for values in self.choices.values() for value in values]
        for file in [self.input, *files]:
            if file and file.is_file() and file.suffix not in {".exe", ""}:
                digest.update(file.name.encode() + file.read_bytes())
        return digest.hexdigest()[:16]


def _known(table, allowed, where):
    for key in table:
        if key not in allowed:
            raise CheckError(f'{where} has an unknown setting "{key}". Use: {", ".join(sorted(allowed))}.')


def load(path):
    path = Path(path).resolve()
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CheckError(f"There is no file {path.name}.") from None
    except tomllib.TOMLDecodeError as error:
        raise CheckError(f"{path.name} is not valid TOML: {error}") from None
    _known(raw, {"title", "command", "input", "seed", "runs", "timeout", "changes", "result", "data", "map", "choices"}, path.name)

    command, result, data = raw.get("command", ""), raw.get("result", {}), raw.get("data", {})
    if "{output}" not in command:
        raise CheckError("command must contain {output}, the file your analysis writes its result to.")
    if ("{input}" in command) != ("input" in raw):
        raise CheckError("Give both: input = \"your file\" and {input} in command.")
    source = path.parent / raw["input"] if "input" in raw else None
    if source and not source.is_file():
        raise CheckError(f"There is no input file {raw['input']}.")

    _known(result, {"kind", "file", "item", "group", "score", "value", "better", "conclusion", "chance", "tolerance", "label", "people", "coders"}, "[result]")
    _known(data, {"names", "outcome", "unit", "measure", "leave_out", "noise"}, "[data]")
    kind = result.get("kind")
    needs = {"groups": ["item", "group"], "labels": ["item", "label"], "ranking": ["item", "score"], "number": ["value"]}
    if kind not in needs:
        raise CheckError('[result] needs kind = "groups", "labels", "ranking" or "number".')
    if not str(result.get("file", "")).endswith(".npy"):
        for name in needs[kind]:
            if name not in result:
                raise CheckError(f'[result] kind = "{kind}" also needs {name} = "...".')
    if result.get("better", "higher") not in {"higher", "lower"}:
        raise CheckError('better must be "higher" or "lower".')
    if "conclusion" in result and not re.fullmatch(r"\s*(<=|>=|<|>)\s*-?[\d.]+(e-?\d+)?\s*", result["conclusion"]):
        raise CheckError('conclusion must look like "< 0.05" or "> 0.7".')

    if "people" in result:
        if kind != "labels" or not result.get("coders") or not isinstance(result["coders"], list):
            raise CheckError('people needs kind = "labels" and coders = ["column", ...], one column for each person.')
        if not (path.parent / result["people"]).is_file():
            raise CheckError(f"There is no file {result['people']}.")
    choices = raw.get("choices", {})
    for name, values in choices.items():
        if not isinstance(values, list) or len(values) < 2:
            raise CheckError(f"[choices] {name} needs a list of at least two values. The first one is yours.")
        if name in {"input", "output", "seed", "folder"} or "{" + name + "}" not in command:
            raise CheckError(f"[choices] {name} must appear in command as {{{name}}}.")

    asked = raw.get("changes", list(CHANGES))
    for change in asked:
        if change not in CHANGES:
            raise CheckError(f'Unknown change "{change}". Use: {", ".join(CHANGES)}.')
    why = {}
    if "{seed}" not in command:
        why["seed"] = "the command has no {seed}"
    if not choices:
        why["choices"] = "there is no [choices]"
    if not source:
        why |= dict.fromkeys(["row order", "column order", "names", "leave out", "last digits", "shuffle", "plant"],
                             "there is no input file")
    else:
        binary = source.suffix.lower()
        if binary == ".ply":
            why |= {"column order": "a PLY file has fixed columns", "names": "points have no names"}
        elif binary != ".h5ad" and not data.get("names"):
            why["names"] = "[data] names is not set"
        if "outcome" not in data:
            why["shuffle"] = "[data] outcome is not set"
        elif kind == "number" and "chance" not in result and not result.get("conclusion", "").strip().startswith("<"):
            why["shuffle"] = "[result] needs chance, or a conclusion such as \"< 0.05\""
        elif kind != "number":
            why["shuffle"] = 'it needs a result of kind "number"'
        if binary in {".ply", ".h5ad"}:
            why["plant"] = "it needs a CSV or TSV file"
        elif "outcome" not in data or "measure" not in data:
            why["plant"] = "[data] outcome or measure is not set"
        elif kind != "number" or not result.get("conclusion", "").strip().startswith("<") or "chance" in result:
            why["plant"] = 'it needs a p-value with a conclusion such as "< 0.05"'
    return Check(
        path=path, title=raw.get("title", path.stem), command=command, input=source,
        seed=int(raw.get("seed", 0)), runs=int(raw.get("runs", 50)), timeout=float(raw.get("timeout", 3600)),
        result={"better": "higher", "tolerance": 1e-6} | result,
        data={"names": [], "leave_out": 0.05, "noise": 1e-6} | data,
        changes=[c for c in CHANGES if c in asked and c not in why],
        skipped={c: why.get(c, "it was not asked for") for c in CHANGES if c not in asked or c in why},
        map=raw.get("map"), choices=choices,
    )
