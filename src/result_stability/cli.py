"""Find out which results of an analysis survive changes that should not matter."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__, app, mcp, plan, report, runner, verdict
from .results import ResultError
from .tables import TableError

TEMPLATE = '''title   = "My analysis"
command = "python analysis.py {input} {output} --seed {seed}"
input   = "data.csv"
runs    = 50

[result]
kind       = "number"        # or "groups", "labels" or "ranking"
value      = "p"             # the name of the number in the result file
conclusion = "< 0.05"

[data]
outcome = "recovered"        # shuffled, to check that nothing is found in nothing
# measure = "blood_pressure" # a clear difference is added here, to check that it is found
# unit  = "patient"          # when several rows belong to one patient
# names = ["hospital"]       # columns whose names should not matter
'''

JOB = '''#!/bin/bash
#SBATCH --job-name=stability
#SBATCH --array=1-{tasks}
#SBATCH --time={time}
#SBATCH --cpus-per-task=1
#SBATCH --mem={memory}
{more}
result-stability run "{check}" --part "$SLURM_ARRAY_TASK_ID/{tasks}" --jobs 1 --no-report
'''


def _part(text):
    try:
        i, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError("write it as 3/20") from None
    if not 1 <= i <= n:
        raise argparse.ArgumentTypeError("the first number must be between 1 and the second")
    return i, n


def _progress(done, total, record):
    if sys.stderr.isatty() or done == total or done % 50 == 0:
        print(f"\r{done} of {total} runs", end="" if done < total and sys.stderr.isatty() else "\n", file=sys.stderr)


def finish(check, records):
    """Judge the runs and write the report files next to the check file."""
    judgement = verdict.judge(check, records)
    page = check.path.with_name(check.path.stem + "_report.html")
    page.write_text(report.build(check, judgement, records), encoding="utf-8")
    page.with_suffix(".json").write_text(json.dumps(report.as_data(check, judgement), indent=1), encoding="utf-8")
    if judgement.items:
        report.write_items(check, judgement, check.path.with_name(check.path.stem + "_items.csv"))
    return judgement


def _tell(check, judgement):
    print(f"\n{check.title}\n{judgement.headline}\n")
    marks = {"ok": "fine   ", "note": "report ", "problem": "PROBLEM"}
    for finding in judgement.findings:
        print(f"  {marks[finding.level]}  {finding.change:<13} {finding.text}")
    if judgement.people:
        print(f"\n  {report.people_text(judgement.people)}\n")
    for change, why in check.skipped.items():
        print(f"  -        {change:<13} Not tested: {why}.")
    print(f"\nReport: {check.path.with_name(check.path.stem + '_report.html')}")
    return 1 if judgement.problems else 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="result-stability", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("new", help="write a check file to start from")
    new.add_argument("check", nargs="?", default="check.toml")
    go = commands.add_parser("run", help="do the runs and write the report")
    go.add_argument("check")
    go.add_argument("--jobs", type=int, default=max(1, runner.cores() - 1), help="runs at the same time")
    go.add_argument("--part", type=_part, help="do one share of the runs, such as 3/20")
    go.add_argument("--retry", action="store_true", help="do failed runs again")
    go.add_argument("--no-report", action="store_true", help="only save the results")
    write = commands.add_parser("report", help="write the report from saved runs")
    write.add_argument("check")
    job = commands.add_parser("slurm", help="print a job script for a computing cluster")
    job.add_argument("check")
    job.add_argument("--tasks", type=int, default=20, help="number of shares, each with one processor core")
    job.add_argument("--time", default="04:00:00", help="longest time for one share")
    job.add_argument("--memory", default="4G", help="memory for one share")
    job.add_argument("--account", help="the project that pays for the computing, if your cluster asks for one")
    job.add_argument("--partition", help="the queue to use")
    job.add_argument("--setup", help="a command to run first, such as 'source env/bin/activate'")
    page = commands.add_parser("app", help="make and run checks in the browser, with buttons")
    page.add_argument("folder", nargs="?", default=".")
    page.add_argument("--port", type=int, default=0)
    page.add_argument("--no-browser", action="store_true", help="only print the link")
    agent = commands.add_parser("mcp", help="let an AI assistant run the checks in a folder")
    agent.add_argument("folder", nargs="?", default=".")
    args = parser.parse_args(argv)

    try:
        if args.command == "new":
            with open(args.check, "x", encoding="utf-8") as handle:
                handle.write(TEMPLATE)
            print(f"Wrote {args.check}. Change it to fit your analysis, then: result-stability run {args.check}")
            return 0
        if args.command == "app":
            return app.main(args.folder, finish, args.port, not args.no_browser)
        if args.command == "mcp":
            return mcp.main(args.folder, finish)
        check = plan.load(args.check)
        if args.command == "slurm":
            more = "".join(f"#SBATCH --{name}={value}\n" for name, value in (("account", args.account), ("partition", args.partition)) if value)
            more += f"\n{args.setup}" if args.setup else ""
            print(JOB.format(tasks=args.tasks, time=args.time, memory=args.memory, more=more, check=check.path), end="")
            return 0
        if args.command == "run":
            records = runner.run(check, args.part, args.jobs, args.retry, _progress)
            if args.part or args.no_report:
                return 0
        else:
            records, missing = runner.saved(check)
            if missing:
                raise plan.CheckError(f"{len(missing)} runs are not done yet, such as {missing[0]}. "
                                      f"Do them with: result-stability run {args.check}")
        return _tell(check, finish(check, records))
    except FileExistsError:
        print(f"{args.check} already exists.", file=sys.stderr)
    except (plan.CheckError, TableError, ResultError) as error:
        print(error, file=sys.stderr)
    return 2
