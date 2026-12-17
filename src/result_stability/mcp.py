"""Let an AI assistant run checks by itself, through the Model Context Protocol.

The assistant starts `result-stability mcp FOLDER` and talks to it in lines of JSON. It can list the
checks in that folder, run one and read the findings. It cannot write files or start anything else.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import __version__, plan, report, results, runner, verdict
from .tables import TableError

VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
NAME = {"type": "object", "properties": {"check": {"type": "string", "description": "Name of the check file, such as check.toml"}},
        "required": ["check"]}
TOOLS = [
    {"name": "list_checks", "description": "List the check files in the folder, with the analysis that each one tests.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "run_check", "description": "Run an analysis many times with changes that should not matter, and report whether its result holds. "
     "Use this before you call an analysis finished. Runs that are already saved are not repeated.", "inputSchema": NAME},
    {"name": "read_findings", "description": "Read the findings of a check that has been run before.", "inputSchema": NAME},
]


def use(folder, name, options, finish):
    """Do what the assistant asks for, and return it as data."""
    folder = Path(folder).resolve()
    if name == "list_checks":
        found = []
        for path in sorted(folder.glob("*.toml")):
            try:
                check = plan.load(path)
            except plan.CheckError:
                continue
            found.append({"check": path.name, "title": check.title, "command": check.command, "runs": len(check.plan())})
        return found
    if name not in {"run_check", "read_findings"}:
        raise plan.CheckError(f"There is no tool {name}.")
    path = (folder / str(options.get("check", ""))).resolve()
    if path.parent != folder or path.suffix != ".toml":
        raise plan.CheckError("The check must be a .toml file in the folder of this server.")
    check = plan.load(path)
    if name == "run_check":
        return report.as_data(check, finish(check, runner.run(check, jobs=runner.cores())))
    records, missing = runner.saved(check)
    if missing:
        raise plan.CheckError(f"{len(missing)} runs are not done yet. Use run_check.")
    return report.as_data(check, verdict.judge(check, records))


def answer(message, folder, finish):
    """The reply to one message, or None when no reply is expected."""
    method, given = message.get("method"), message.get("params") or {}
    if "id" not in message:
        return None
    reply = {"jsonrpc": "2.0", "id": message["id"]}
    if method == "initialize":
        asked = given.get("protocolVersion")
        return reply | {"result": {"protocolVersion": asked if asked in VERSIONS else VERSIONS[0], "capabilities": {"tools": {}},
                                   "serverInfo": {"name": "result-stability", "version": __version__}}}
    if method == "ping":
        return reply | {"result": {}}
    if method == "tools/list":
        return reply | {"result": {"tools": TOOLS}}
    if method == "tools/call":
        try:
            found, wrong = use(folder, given.get("name"), given.get("arguments") or {}, finish), False
        except (plan.CheckError, TableError, results.ResultError, OSError) as error:
            found, wrong = str(error), True
        text = found if wrong else json.dumps(found, ensure_ascii=False, indent=1)
        return reply | {"result": {"content": [{"type": "text", "text": text}], "isError": wrong}}
    return reply | {"error": {"code": -32601, "message": f"Unknown method {method}"}}


def main(folder, finish, lines=sys.stdin, out=sys.stdout):
    for line in lines:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
            reply = answer(message, folder, finish) if isinstance(message, dict) else None
        except ValueError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "This is not valid JSON"}}
        if reply is not None:
            out.write(json.dumps(reply, ensure_ascii=False) + "\n")
            out.flush()
    return 0
