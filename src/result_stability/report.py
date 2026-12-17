"""Write the findings as a web page that works offline and can be archived with a paper."""

from __future__ import annotations

import base64
import csv
import hashlib
import platform
from datetime import date
from html import escape

import numpy as np

from . import __version__
from .plan import CHANGES, LITTLE, NEVER, NOTHING, SOMETHING, CheckError
from .verdict import SAFE, number, percent

LEVELS = {"ok": ("Fine", "&#10003;"), "note": ("Report it", "!"), "problem": ("Problem", "&#10005;")}
TITLES = {
    NEVER: ("Changes that must not matter", "Any effect here needs an explanation."),
    LITTLE: ("Changes that should matter little", "The result may move, but the conclusion should hold."),
    NOTHING: ("Data with nothing to find", "The outcome was shuffled, so a sound analysis finds nothing."),
    SOMETHING: ("Data with something to find", "A clear difference was added, so a sound analysis finds it as often as a simple test does."),
}


def methods_text(check, judgement):
    """A paragraph that can go into the methods section of a paper."""
    spec, by = check.result, {f.change: f for f in judgement.findings}
    parts = [f"We checked how stable this result is with Result Stability {__version__}."]
    main = by.get(judgement.basis)
    if main:
        parts.append(f"We repeated the analysis {main.runs} times; each time we {CHANGES[main.change][1]}.")
        if spec["kind"] == "groups":
            parts.append(f"{main.text} The mean adjusted Rand index against the first run was {judgement.agreement:.2f}.")
        else:
            parts.append(main.text)
    for change, finding in by.items():
        if finding.group == NOTHING:
            parts.append(f"We also repeated it on {finding.runs} data sets in which the outcome was shuffled. {finding.text}")
        elif finding.group == SOMETHING:
            parts.append(f"In {finding.runs} further data sets we shuffled the outcome and added a difference of one standard deviation. {finding.text}")
        elif change == "choices":
            parts.append(f"We also {CHANGES[change][1]}. {finding.text}")
        elif finding.level == "problem" and change != judgement.basis:
            parts.append(f"When we {CHANGES[change][1]}, the result was different: {finding.text}")
    fine = [c for c, f in by.items() if f.group == NEVER and f.level == "ok"]
    if judgement.people:
        parts.append(people_text(judgement.people))
    if fine:
        parts.append(f"These changes had no effect: {', '.join(fine)}.")
    return " ".join(parts)


def people_text(p):
    """Agreement with people, in one or two sentences."""
    text = (f"On {p['items']:,} items that people had labelled, the agreement with them was {p['kappa']:.2f} "
            f"(Cohen's kappa, 95% interval {p['interval'][0]:.2f} to {p['interval'][1]:.2f}).")
    if p["between_people"] is not None:
        text += f" The people agreed with each other at {p['between_people']:.2f}."
    return text


def as_data(check, judgement):
    """The findings for other programs, such as a test server or an AI coding assistant."""
    return {
        "tool": f"result-stability {__version__}", "title": check.title, "headline": judgement.headline,
        "passed": not judgement.problems, "based_on": judgement.basis, "adjusted_rand_index": judgement.agreement,
        "findings": [{"change": f.change, "kind": f.group, "level": f.level, "text": f.text, "runs": f.runs,
                      "share_held": f.held} for f in judgement.findings],
        "not_tested": check.skipped, "groups": judgement.groups, "people": judgement.people, "methods_text": methods_text(check, judgement),
    }


def write_items(check, judgement, path):
    """For groupings: how often each item kept its group, to mark uncertain items in other figures."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        rows = csv.writer(handle, lineterminator="\n")
        rows.writerow(["item", "group", "share_of_runs_in_group"])
        rows.writerows((i, judgement.reference[i], f"{share:.3f}") for i, share in judgement.items.items())


def _strip(values, low, high, kind, limit, first):
    """One dot per run on a shared scale. Dots are spread over height so that they do not hide each other."""
    if not values:
        return ""
    wide, tall, pad = 240, 40, 8
    at = lambda v: pad + (wide - 2 * pad) * ((v - low) / (high - low) if high > low else 0.5)
    rng = np.random.default_rng(0)
    out = [f'<svg class="strip" viewBox="0 0 {wide} {tall}" role="img" aria-label="{len(values)} runs, '
           f'from {number(min(values))} to {number(max(values))}">',
           f'<line class="axis" x1="{pad}" x2="{wide - pad}" y1="{tall / 2}" y2="{tall / 2}"/>']
    for mark, name in ((limit, "limit"), (first, "first")):
        if mark is not None and low <= mark <= high:
            out.append(f'<line class="{name}" x1="{at(mark):.1f}" x2="{at(mark):.1f}" y1="3" y2="{tall - 3}"/>')
    for value, shift in zip(values, rng.uniform(-11, 11, len(values))):
        label = f"{100 * value:.1f}% moved" if kind in {"groups", "labels"} else number(value)
        out.append(f'<circle cx="{at(value):.1f}" cy="{tall / 2 + shift:.1f}" r="4"><title>{label}</title></circle>')
    return "".join(out) + "</svg>"


def _findings(check, judgement):
    spec, html = check.result, []
    shown = [v for f in judgement.findings for v in f.values]
    if spec["kind"] == "number":
        # Distances and values are on different scales, so changes without effect show no dots.
        drawn = {f.change: f.values if f.group != NEVER else [] for f in judgement.findings}
        shown = [v for values in drawn.values() for v in values] + [judgement.reference]
        low, high = min(shown), max(shown)
    else:
        drawn = {f.change: f.values for f in judgement.findings}
        low, high = 0, max([*shown, 0.01])
    limit = float(spec["conclusion"].strip().lstrip("<>= ")) if "conclusion" in spec and spec["kind"] == "number" else None
    first = judgement.reference if spec["kind"] == "number" else None
    for group, (title, lead) in TITLES.items():
        rows = [f for f in judgement.findings if f.group == group]
        if not rows:
            continue
        html.append(f"<h3>{title}</h3><p class='lead'>{lead}</p><div class='rows'>")
        for f in rows:
            name, sign = LEVELS[f.level]
            html.append(
                f'<div class="row"><div class="what"><b>{escape(f.change.capitalize())}</b>'
                f"<span>We {CHANGES[f.change][1]}.</span></div>"
                f'<div class="seen">{_strip(drawn[f.change], low, high, spec["kind"], limit, first)}<p>{escape(f.text)}</p></div>'
                f'<div class="chip {f.level}"><i aria-hidden="true">{sign}</i>{name}</div></div>')
        html.append("</div>")
    if spec["kind"] in {"groups", "labels"}:
        html.append(f'<p class="scale">Each dot is one run. Left is 0% of items changed, right is {100 * high:.0f}%.</p>')
    elif spec["kind"] == "number":
        marks = " The dashed line is the limit of the conclusion." if limit is not None else ""
        html.append(f'<p class="scale">Each dot is one run, from {number(low)} to {number(high)}. '
                    f"The solid line is the first run.{marks}</p>")
    return "".join(html)


def _groups(judgement, word):
    if not judgement.groups:
        return ""
    rows = []
    for g in judgement.groups[:25]:
        goes = f"{word} {escape(g['goes'])}" if g["goes"] and g["goes"] != "a new group" else (g["goes"] or "stay together")
        rows.append(f"<tr><td>{escape(g['group'])}</td><td class='n'>{g['size']:,}</td>"
                    f"<td><div class='bar'><i style='width:{100 * g['mean']:.1f}%'></i></div></td>"
                    f"<td class='n'>{percent(g['mean'])}</td><td>{goes}</td></tr>")
    more = f"<p class='scale'>The {len(judgement.groups) - 25} most stable {word}s are left out.</p>" if len(judgement.groups) > 25 else ""
    return (f"<section><h2>Which {word}s are uncertain</h2><p class='lead'>Least stable first. An uncertain {word} can still be "
            f"right, but its border is not settled by these data.</p><div class='wide'><table><thead><tr><th>{word.capitalize()}</th>"
            "<th class='n'>Items</th><th>How often items stay</th><th class='n'></th><th>Otherwise they go to</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>{more}</section>")


def _people(p):
    if not p:
        return ""
    if p["between_people"] is None:
        note = "There is only one set of labels from people, so this does not show how hard the task is for them."
    elif p["interval"][1] < p["between_people"]:
        note = "The analysis agrees with people less than people agree with each other."
    else:
        note = "The analysis agrees with people about as well as they agree with each other."
    rows = "".join(f"<tr><td>{escape(r['label'])}</td><td class='n'>{r['items']:,}</td><td><div class='bar'><i style='width:{100 * r['same']:.1f}%'></i></div></td>"
                   f"<td class='n'>{percent(r['same'])}</td></tr>" for r in p["by_label"])
    spread = f" Over all repeated runs it was {p['runs'][0]:.2f} to {p['runs'][1]:.2f}." if p["runs"] else ""
    return (f"<section><h2>Compared with people</h2><p class='lead'>{note}</p><p>{escape(people_text(p))}{spread} Kappa is 1 for full agreement and 0 for "
            "what chance would give.</p><div class='wide'><table><thead><tr><th>Label given by people</th><th class='n'>Items</th>"
            f"<th>How often the analysis gives the same</th><th class='n'></th></tr></thead><tbody>{rows}</tbody></table></div></section>")


def _map(check, judgement):
    if not check.map or not judgement.items:
        return ""
    file = check.path.parent / check.map["file"]
    if not file.is_file():
        raise CheckError(f"There is no map file {check.map['file']}.")
    with open(file, encoding="utf-8-sig", newline="") as handle:
        places = {r[check.map["item"]]: (float(r[check.map["x"]]), float(r[check.map["y"]])) for r in csv.DictReader(handle)}
    items = [i for i in judgement.items if i in places]
    if not items:
        raise CheckError(f"The map file {check.map['file']} has none of the items.")
    xy = np.array([places[i] for i in items])
    low, span = xy.min(0), np.ptp(xy, axis=0)
    xy = np.round((xy - low) / span.max() * 4095).astype("<u2")
    stay = np.round(np.array([judgement.items[i] for i in items]) * 100).astype("u1")
    pack = lambda a: base64.b64encode(a.tobytes()).decode()
    unsure = int((stay < 100 * SAFE).sum())
    return (f"<section><h2>Where the uncertain items are</h2><p class='lead'>{unsure:,} of {len(items):,} items changed group in more "
            "than 1 of 10 runs. Stronger colour means more often.</p>"
            f"<canvas id='map' data-tall='{span[1] / span.max():.3f}' role='img' aria-label='Map of all items. {unsure} are uncertain.'></canvas>"
            "<p class='legend'><span><i class='stays'></i>Stays in its group</span><span><i class='moves'></i>Changes group</span></p>"
            f"<script>const XY='{pack(xy)}',STAY='{pack(stay)}';{MAP}</script></section>")


MAP = """
const raw=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)),xy=new Uint16Array(raw(XY).buffer),stay=raw(STAY);
function draw(){const c=document.getElementById('map'),w=c.clientWidth,h=Math.round(Math.min(w*c.dataset.tall,620))+16,d=devicePixelRatio||1;
c.style.height=h+'px';c.width=w*d;c.height=h*d;const g=c.getContext('2d'),s=Math.min((w-16)/4095,(h-16)/(4095*c.dataset.tall)),
style=getComputedStyle(document.documentElement),r=stay.length>4000?1.6:2.4;g.scale(d,d);
const left=(w-4095*s)/2;for(const late of [0,1])for(let i=0;i<stay.length;i++){const sure=stay[i]>=90;if(sure==!!late)continue;
g.fillStyle=style.getPropertyValue(sure?'--quiet':'--moves');g.globalAlpha=sure?.55:Math.min(1,.45+(100-stay[i])/110);
g.beginPath();g.arc(left+xy[2*i]*s,h-8-xy[2*i+1]*s,sure?r:r+.6,0,7);g.fill()}}
draw();addEventListener('resize',draw);matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);
"""

STYLE = """
:root{color-scheme:light dark;--page:#fff;--ink:#191919;--soft:#5f5f5f;--line:#e3e3e3;--quiet:#9aa7b5;--moves:#e2600f;--blue:#257de0;
--ok:#006c10;--note:#8a5a00;--bad:#b42324;--okbg:#e8f5ea;--notebg:#fdf1d8;--badbg:#fbe6e6}
@media(prefers-color-scheme:dark){:root{--page:#191919;--ink:#efefef;--soft:#a8a8a8;--line:#363636;--quiet:#6f7c8a;--moves:#f0762f;--blue:#338ced;
--ok:#6fd17f;--note:#f2c25c;--bad:#f58b8b;--okbg:#1c3020;--notebg:#362c14;--badbg:#3c2020}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:920px;margin:0 auto;padding:40px 20px 64px}h1{font-size:17px;font-weight:600;margin:0;color:var(--soft)}
.headline{font-size:clamp(26px,5vw,38px);line-height:1.2;font-weight:650;margin:10px 0 14px;text-wrap:balance}h2{font-size:22px;margin:52px 0 4px}h3{font-size:16px;margin:28px 0 0}
p{margin:0 0 12px}.lead,.scale,.what span{color:var(--soft)}.scale{font-size:14px;margin-top:12px}
.rows{border-top:1px solid var(--line);margin-top:8px}.row{display:grid;grid-template-columns:220px 1fr 108px;gap:8px 24px;padding:14px 0;border-bottom:1px solid var(--line)}
.what b{display:block}.what span{font-size:14px;line-height:1.4;display:block}.seen p{margin:2px 0 0}.strip{width:240px;max-width:100%;height:40px;display:block}
.strip .axis{stroke:var(--line)}.strip .first{stroke:var(--ink);stroke-width:1.5}.strip .limit{stroke:var(--soft);stroke-dasharray:3 3}.strip circle{fill:var(--blue);fill-opacity:.5}
.chip{align-self:start;justify-self:end;font-size:14px;font-weight:600;border-radius:6px;padding:3px 9px;white-space:nowrap}.chip i{font-style:normal;margin-right:6px}
.chip.ok{color:var(--ok);background:var(--okbg)}.chip.note{color:var(--note);background:var(--notebg)}.chip.problem{color:var(--bad);background:var(--badbg)}
.wide{overflow-x:auto}table{border-collapse:collapse;width:100%;margin-top:10px;font-variant-numeric:tabular-nums}th{font-weight:600;font-size:14px;color:var(--soft);text-align:left}
th,td{padding:7px 14px 7px 0;border-bottom:1px solid var(--line)}.n{text-align:right}.bar{width:150px;height:10px;border-radius:0 4px 4px 0;background:var(--line);overflow:hidden}.bar i{display:block;height:100%;background:var(--blue)}
canvas{display:block;width:100%;margin-top:12px}.legend{display:flex;gap:20px;font-size:14px;color:var(--soft);margin-top:10px}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px}
.stays{background:var(--quiet)}.moves{background:var(--moves)}blockquote{margin:12px 0 0;padding:16px 18px;border:1px solid var(--line);border-radius:8px}
ul{margin:8px 0 0;padding-left:20px}dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 20px;margin:10px 0 0;font-size:14px}dt{color:var(--soft)}dd{margin:0;overflow-wrap:anywhere}
@media(max-width:640px){.row{grid-template-columns:1fr auto}.seen{grid-column:1/-1;grid-row:2}dl{grid-template-columns:1fr;gap:0}dd{margin-bottom:8px}}
"""


def build(check, judgement, records):
    counts = {level: sum(f.level == level for f in judgement.findings) for level in LEVELS}
    done, seconds = len(records), sum(r.get("seconds", 0) for r in records)
    words = [f"{counts['problem']} {'problem' if counts['problem'] == 1 else 'problems'}",
             f"{counts['note']} to report", f"{counts['ok']} fine"]
    skipped = "".join(f"<li>{escape(c.capitalize())}: {escape(why)}.</li>" for c, why in check.skipped.items())
    record = {"Command": check.command, "Runs": f"{done:,} in total, {seconds / 60:.0f} minutes of computing",
              "Tool": f"Result Stability {__version__}, Python {platform.python_version()}, {platform.system()}",
              "Date": date.today().isoformat()}
    if check.input:
        digest = hashlib.sha256(check.input.read_bytes()).hexdigest()
        record["Input"] = f"{check.input.name}, SHA-256 {digest[:16]}"
    facts = "".join(f"<dt>{k}</dt><dd>{escape(v)}</dd>" for k, v in record.items())
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(check.title)}: stability report</title><style>{STYLE}</style></head><body><main>
<h1>{escape(check.title)}</h1><p class="headline">{escape(judgement.headline)}</p><p class="lead">{', '.join(words)}.</p>
<section><h2>What we changed and what happened</h2>{_findings(check, judgement)}</section>
{_people(judgement.people)}{_groups(judgement, check.result["kind"][:-1])}{_map(check, judgement)}
<section><h2>For your methods section</h2><blockquote>{escape(methods_text(check, judgement))}</blockquote></section>
<section><h2>What this check cannot tell you</h2><p class="lead">A result can be stable and still be wrong. This check does not see a wrong unit, a wrong column or a biased sample.</p>
{f'<p>Not tested:</p><ul>{skipped}</ul>' if skipped else ''}</section>
<section><h2>Record</h2><dl>{facts}</dl></section></main></body></html>
"""
