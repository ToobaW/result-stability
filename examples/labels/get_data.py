"""Get 150 short comments with the feeling that people gave them, from the GoEmotions collection.

Every comment was read by three or more people, and at least two of them chose the same emotion.
The comments come from Reddit. Some of them are rude.
"""

import csv
import io
import json
import random
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
here = Path(__file__).parent


def get(name):
    with urllib.request.urlopen(URL + name) as page:
        return page.read().decode("utf-8")


emotions = get("emotions.txt").split()
feeling = {emotion: kind for kind, names in json.loads(get("sentiment_mapping.json")).items() for emotion in names} | {"neutral": "neutral"}
found = {"positive": [], "negative": [], "neutral": []}
for text, numbers, name in csv.reader(io.StringIO(get("test.tsv")), delimiter="\t", quoting=csv.QUOTE_NONE):
    kinds = {feeling[emotions[int(n)]] for n in numbers.split(",")}
    if len(kinds) == 1 and kinds <= found.keys() and 20 <= len(text) <= 200:
        found[kinds.pop()].append((name, " ".join(text.split())))

random.seed(0)
rows = [(name, text, kind) for kind, texts in found.items() for name, text in random.sample(texts, 50)]
random.shuffle(rows)
with open(here / "comments.csv", "w", encoding="utf-8", newline="") as out:
    csv.writer(out).writerows([("id", "text"), *((name, text) for name, text, _ in rows)])
with open(here / "people.csv", "w", encoding="utf-8", newline="") as out:
    csv.writer(out).writerows([("id", "people"), *((name, kind) for name, _, kind in rows)])
print(len(rows), "comments")
