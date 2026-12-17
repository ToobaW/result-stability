"""Run the check on both versions of every case and write down what it finds, including what it misses."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from cases import CASES

from result_stability import plan, runner, verdict

here = Path(__file__).parent
work = here / "work"


def check_of(name, version):
    case = CASES[name]
    folder = work / f"{name}_{version}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = case["make"](np.random.default_rng(2026))
    with open(folder / "data.csv", "w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    python, script = Path(sys.executable).as_posix(), (here / "cases.py").as_posix()
    result = {"kind": "groups", "item": "id", "group": "group"} if case.get("groups") else {"kind": "number", "value": "value"}
    result |= {k: case[k] for k in ("conclusion", "chance") if k in case}
    data = {k: case[k] for k in ("outcome", "unit", "names") if k in case}
    text = [f'title = {json.dumps(case["title"])}', f'command = \'"{python}" "{script}" {name} {version} {{input}} {{output}} --seed {{seed}}\'',
            'input = "data.csv"', "runs = 100", "[result]", *(f"{k} = {json.dumps(v)}" for k, v in result.items()),
            "[data]", *(f"{k} = {json.dumps(v)}" for k, v in data.items())]
    (folder / "check.toml").write_text("\n".join(text) + "\n", encoding="utf-8")
    return plan.load(folder / "check.toml")


def judge(name, version):
    check = check_of(name, version)
    judgement = verdict.judge(check, runner.run(check, jobs=2))
    problems = [f.change for f in judgement.findings if f.level == "problem"]
    shaky = [f.change for f in judgement.findings if f.change == "seed" and f.level == "note"]
    return problems, shaky, {f.change: f.text for f in judgement.findings}


def main():
    rows = []
    for name in CASES:
        wrong, shaky, said = judge(name, "wrong")
        alarm, shaky_sound, _ = judge(name, "sound")
        by = wrong or [c for c in shaky if c not in shaky_sound]
        rows.append({"case": name, "mistake": CASES[name]["title"], "found": "yes" if by else "no", "found_by": ", ".join(by),
                     "false_alarm": ", ".join(alarm), "what_it_said": said[by[0]] if by else ""})
        print(f"{name:26} {'found by ' + rows[-1]['found_by'] if by else 'MISSED':46} {'FALSE ALARM ' + rows[-1]['false_alarm'] if alarm else ''}", flush=True)
    with open(here / "results.csv", "w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nFound {sum(r['found'] == 'yes' for r in rows)} of {len(rows)} mistakes, "
          f"{sum(bool(r['false_alarm']) for r in rows)} false alarms on {len(rows)} sound analyses")


if __name__ == "__main__":
    main()
