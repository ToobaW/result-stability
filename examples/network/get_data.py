"""Download the EuroSiS network: 1,285 European organisations in science and society, and the links between their websites."""

import csv
import io
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

URL = "https://raw.githubusercontent.com/gephi/gephi.github.io/master/datasets/eurosis.gexf.zip"
G = "{http://www.gephi.org/gexf}"
here = Path(__file__).parent
with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read())) as archive:
    root = ET.fromstring(archive.read(archive.namelist()[0]))
with open(here / "organisations.csv", "w", encoding="utf-8", newline="") as out:
    rows = csv.writer(out, lineterminator="\n")
    rows.writerow(["id", "name", "country", "type", "x", "y"])
    for node in root.iter(f"{G}node"):
        facts = {value.get("id"): value.get("value") for value in node.iter(f"{G}attvalue")}
        place = next(child for child in node if child.tag.endswith("position"))
        rows.writerow([node.get("id"), node.get("label").strip(), facts["1"], facts["2"], place.get("x"), place.get("y")])
links = {tuple(sorted((e.get("source"), e.get("target")), key=int)) for e in root.iter(f"{G}edge")}
links = sorted((pair for pair in links if pair[0] != pair[1]), key=lambda pair: (int(pair[0]), int(pair[1])))
(here / "links.csv").write_text("source,target\n" + "".join(f"{a},{b}\n" for a, b in links))
print(f"{len({i for pair in links for i in pair})} organisations, {len(links)} links")
