"""The same comparison, with a mistake. Can you find it? The check can."""

import csv
import json
import sys

from scipy.stats import ttest_ind

with open(sys.argv[1], encoding="utf-8") as file:
    rows = list(csv.DictReader(file))[:30]
groups = {name: [float(r["blood_pressure"]) for r in rows if r["group"] == name] for name in ("treatment", "control")}
with open(sys.argv[2], "w", encoding="utf-8") as file:
    json.dump({"p": ttest_ind(groups["treatment"], groups["control"], equal_var=False).pvalue}, file)
