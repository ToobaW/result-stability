"""The app: make a check, run it and read the report in the browser, without writing a check file by hand.

It is a small web server that only this computer can reach. Because it starts programs, every request
needs a key that is made anew each time, and only files in the chosen folder can be used.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import plan, results, runner
from .tables import TableError

STARTS = {".py": "python", ".r": "Rscript", ".jl": "julia", ".sh": "bash"}
WAYS = {"seed option": "{input} {output} --seed {seed}", "seed last": "{input} {output} {seed}", "no seed": "{input} {output}"}
PROBLEMS = (plan.CheckError, TableError, results.ResultError, OSError, ValueError, KeyError, TypeError)


def check_text(form):
    """Turn the answers of the form into the text of a check file."""
    script = Path(form["script"])
    if script.suffix.lower() not in STARTS:
        raise plan.CheckError("Choose a script that ends in .py, .R, .jl or .sh.")
    value = lambda v: json.dumps(v, ensure_ascii=False)
    lines = [f"title   = {value(form['title'].strip() or script.stem)}",
             f"""command = {value(f'{STARTS[script.suffix.lower()]} "{script.name}" {WAYS[form["way"]]}')}""",
             f"input   = {value(form['input'])}", f"runs    = {min(1000, max(10, int(form.get('runs') or 50)))}"]
    for table, names in (("result", ("kind", "value", "conclusion", "item", "group", "label", "score")),
                         ("data", ("outcome", "measure", "unit", "names"))):
        lines += ["", f"[{table}]", *(f"{n} = {value(form[n])}" for n in names if form.get(n))]
    return "\n".join(lines) + "\n"


class App:
    """What the app knows: its folder, its key and the check that is running."""

    def __init__(self, folder, finish):
        self.folder, self.finish = Path(folder).resolve(), finish
        self.key, self.lock, self.halt = secrets.token_urlsafe(24), threading.Lock(), threading.Event()
        self.state = {"running": False, "done": 0, "total": 0, "check": None, "error": None, "headline": None}

    def file(self, name, *endings):
        """A file directly in the folder. Anything that points elsewhere is refused."""
        path = (self.folder / str(name)).resolve()
        if path.parent != self.folder or path.suffix.lower() not in endings:
            raise plan.CheckError(f"{name} is not a file of the right kind in this folder.")
        return path

    def files(self):
        found = {"folder": self.folder.name, "data": [], "scripts": [], "checks": []}
        for path in sorted(p for p in self.folder.iterdir() if p.is_file()):
            ending = path.suffix.lower()
            if ending in {".csv", ".tsv"}:
                with open(path, encoding="utf-8-sig", errors="replace") as handle:
                    first = handle.readline().rstrip("\r\n")
                mark = max(",\t;", key=first.count)
                found["data"].append({"name": path.name, "columns": [c.strip('"') for c in first.split(mark)][:500]})
            elif ending in STARTS:
                found["scripts"].append(path.name)
            elif ending == ".toml":
                try:
                    check = plan.load(path)
                except PROBLEMS:
                    continue
                found["checks"].append({"name": path.name, "title": check.title, "command": check.command,
                                        "report": path.with_name(path.stem + "_report.html").is_file()})
        return found

    def save(self, form):
        name = re.sub(r"[^\w-]+", "_", form.get("title", "").strip().lower()).strip("_") or "check"
        path = self.folder / f"{name}.toml"
        if path.exists() and not form.get("replace"):
            return {"exists": path.name}
        self.file(form["input"], ".csv", ".tsv")
        self.file(form["script"], *STARTS)
        before = path.read_text(encoding="utf-8") if path.exists() else None
        path.write_text(check_text(form), encoding="utf-8")
        try:
            plan.load(path)
        except plan.CheckError:  # do not leave a file behind that does not work
            path.unlink() if before is None else path.write_text(before, encoding="utf-8")
            raise
        return {"check": path.name, "text": path.read_text(encoding="utf-8")}

    def start(self, name):
        check = plan.load(self.file(name, ".toml"))
        with self.lock:
            if self.state["running"]:
                raise plan.CheckError("Another check is still running.")
            self.state = {"running": True, "done": 0, "total": len(check.plan()), "check": name, "error": None, "headline": None}
            self.halt.clear()
        threading.Thread(target=self._work, args=(check,), daemon=True).start()
        return self.state

    def _work(self, check):
        def progress(done, total, record):
            self.state["done"] = done

        try:
            records = runner.run(check, jobs=runner.cores(), progress=progress, stop=self.halt.is_set, retry=True)
            if self.halt.is_set():
                self.state["error"] = "Stopped. The runs that were done are saved, so you can continue later."
            else:
                self.state["headline"] = self.finish(check, records).headline
        except PROBLEMS as error:
            self.state["error"] = str(error)
        finally:
            self.state["running"] = False


def _handler(app):
    class Handler(BaseHTTPRequestHandler):
        def answer(self, status, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def allowed(self, query):
            """Only this computer, and only the page that was opened with the key."""
            port = self.server.server_address[1]
            given = self.headers.get("X-Key") or query.get("key", "")
            return (self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}
                    and secrets.compare_digest(given.encode(), app.key.encode()))

        def handle_request(self, form):
            parts = urlsplit(self.path)
            query = {k: v[0] for k, v in parse_qs(parts.query).items()}
            if not self.allowed(query):
                return self.answer(403, {"error": "This page needs the link that the program printed."})
            try:
                if form is None and parts.path == "/":
                    return self.answer(200, (files("result_stability") / "app.html").read_bytes(), "text/html")
                if form is None and parts.path == "/report":
                    check = app.file(query.get("check", ""), ".toml")
                    return self.answer(200, check.with_name(check.stem + "_report.html").read_bytes(), "text/html")
                ask = {"/files": lambda: app.files(), "/state": lambda: app.state} if form is None else {
                    "/save": lambda: app.save(form), "/run": lambda: app.start(form["check"]), "/stop": lambda: app.halt.set() or {}}
                if parts.path not in ask:
                    return self.answer(404, {"error": "There is no such page."})
                return self.answer(200, ask[parts.path]())
            except PROBLEMS as error:
                return self.answer(400, {"error": str(error)})

        def do_GET(self):
            self.handle_request(None)

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            try:
                form = json.loads(self.rfile.read(size)) if 0 < size < 1_000_000 else {}
            except ValueError:
                return self.answer(400, {"error": "The request cannot be read."})
            self.handle_request(form if isinstance(form, dict) else {})

        def log_message(self, *args):
            pass

    return Handler


def serve(folder, finish, port=0):
    """Return the server and the link that opens the app."""
    app = App(folder, finish)
    server = ThreadingHTTPServer(("127.0.0.1", port), _handler(app))
    server.daemon_threads = True
    return server, f"http://127.0.0.1:{server.server_address[1]}/?key={app.key}", app


def main(folder, finish, port=0, show=True):
    if not Path(folder).is_dir():
        raise plan.CheckError(f"There is no folder {folder}.")
    server, link, app = serve(folder, finish, port)
    print(f"Result Stability is open at {link}\nOnly this computer can use it. Press Ctrl+C to close it.")
    if show:
        webbrowser.open(link)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        app.halt.set()
        print("\nClosed. Finished runs are saved.")
    return 0
