"""Let a language model on this computer give each text a label. Nothing is sent over the internet.

Needs Ollama (https://ollama.com) and a model, for example: ollama pull llama3.2:3b
"""

import argparse
import csv
import json
import os
import re
import urllib.request
from pathlib import Path

args = argparse.ArgumentParser()
args.add_argument("input")
args.add_argument("output")
args.add_argument("--seed", type=int, default=0)
args.add_argument("--prompt", default="prompt_1.txt")
args.add_argument("--model", default="llama3.2:3b")
args.add_argument("--temperature", type=float, default=0.7, help="0 makes the model choose the most likely word every time")
args = args.parse_args()

SERVER = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
LABELS = ("positive", "negative", "neutral")
prompt = Path(args.prompt).read_text(encoding="utf-8")


def ask(text):
    question = {"model": args.model, "prompt": prompt.replace("{text}", text), "stream": False,
                "options": {"seed": args.seed, "temperature": args.temperature, "num_predict": 8}}
    request = urllib.request.Request(SERVER + "/api/generate", data=json.dumps(question).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as reply:
        answer = json.loads(reply.read())["response"].lower()
    said = [word for word in re.findall(r"[a-z]+", answer) if word in LABELS]
    return said[0] if said else "no label"  # an answer that does not fit is a result too


with open(args.input, encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))
with open(args.output, "w", encoding="utf-8", newline="") as file:
    out = csv.writer(file)
    out.writerow(["id", "label"])
    out.writerows([row["id"], ask(row["text"])] for row in rows)
