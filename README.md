# Result Stability

Find out which research results survive changes that should not matter, such as the random seed or the order of the rows.

[**Try the demonstration**](https://toobaw.github.io/result-stability/) · [Method](docs/METHOD.md) · [Known mistakes it finds and misses](mistakes/results.csv)

![Blood cells, a network of organisations and a 3D scan. Pink marks what lands in another group when only the random seed changes.](docs/three-fields.png)

*The same method and data, run again with another random seed. Pink marks everything that lands in another group than in the first run.*

## Why

In research nobody knows the right answer in advance, so ordinary software tests do not work. An analysis can run without an error and still be wrong, or be right only by luck. This matters more now that AI assistants write much of the code: in a 2026 test, [476 of the 1,849 agent runs](https://arxiv.org/abs/2612.02482) that finished without an error gave a wrong result.

But we do know what should *not* change a result. Result Stability runs your analysis many times, changes one such thing at a time, and tells you what holds.

- **It works with any language.** If your analysis runs from the command line, it can be checked. Your code does not change.
- **It separates mistakes from chance.** If your analysis uses random numbers, an effect counts as a problem only when it is larger than that of a new random seed.
- **It looks for findings in nothing.** It shuffles the outcome and checks that your analysis then finds nothing.
- **It is ready for long analyses.** Runs are saved, can continue after an interruption and can be spread over a computing cluster.

## What it shows on real data

The same grouping method (Leiden, usual settings) in three fields. "Stable" means: in the same group in at least 9 of 10 runs.

| Field | What is grouped | Setting | Stable with another seed | Stable with 5% left out |
|---|---|---|---|---|
| Health | 2,638 blood cells | the tutorial's, 0.7 | 93% | 88% |
| Health | the same cells | the program's default, 1.0 | 71% | 52% |
| Society | 1,285 European organisations | 1.0 | 92% | 90% |
| Engineering | 20,000 points of a 3D scan | 1.0 | 56% | 49% |

One small setting decides whether the cell groups hold, and the program gives no sign of it. In the network, the first run puts most Portuguese and Italian organisations in one community. That holds in 64 of 100 runs.

## Start

```bash
pip install git+https://github.com/ToobaW/result-stability
```

Write a check file, `check.toml`:

```toml
title   = "Does the treatment help?"
command = "Rscript analysis.R {input} {output} {seed}"
input   = "patients.csv"
runs    = 100

[result]
kind       = "number"        # or "groups" or "ranking"
value      = "p"             # its name in the result file (.json or .csv)
conclusion = "< 0.05"

[data]
outcome = "recovered"        # shuffled, to check that nothing is found in nothing
unit    = "patient"          # when several rows belong to one patient
names   = ["hospital"]       # columns whose names should not matter
```

Run it:

```bash
result-stability run check.toml
```

You get a report (`check_report.html`, [see an example](https://toobaw.github.io/result-stability/example-report.html)), the same findings for other programs (`check_report.json`) and, for groups, the stability of every item (`check_items.csv`). The report includes a paragraph for your methods section.

| Your result is | Use | Your analysis writes |
|---|---|---|
| a p-value, an accuracy, an effect | `kind = "number"`, `value` | `{"p": 0.03}` as JSON, or a CSV file with one row |
| clusters, communities, segments | `kind = "groups"`, `item`, `group` | a CSV file with one row per item, or a `.npy` array in the order of the input |
| a comparison of methods | `kind = "ranking"`, `item`, `score` | a CSV file with one row per method |

Inputs can be CSV, TSV, AnnData (`.h5ad`) or binary PLY files.

## On a computing cluster

```bash
result-stability slurm check.toml --tasks 20 > job.sh
sbatch job.sh
result-stability report check.toml      # when the job is done
```

On other systems, start `result-stability run check.toml --part 3/20 --no-report` yourself, once for each part.

## With an AI coding assistant or a test server

The command ends with 0 when nothing is wrong, 1 when it found a problem and 2 when the check could not run. `check_report.json` lists every finding with a plain explanation. An assistant can use it as an independent check before it calls an analysis finished.

## What it finds and what it misses

The tool was tested on twenty small analyses, each in a sound version and in a version with one well-known mistake. It found **15 of 20** mistakes and raised **no false alarms** on the sound versions.

| It finds | It misses |
|---|---|
| training data that leaks into test data (5 kinds) | a one-sided test chosen afterwards (needs 500 runs, not 100) |
| p-values that are too small (4 kinds) | a test that is too weak for paired data |
| rows that no longer match, a forgotten row limit | numbers sorted as text |
| results that depend on names, on a set or on a missing seed | a code for missing values that is averaged |
| clusters that depend on one lucky start | mixed units |

A result can be stable and still be wrong. The tool does not see a wrong unit, a wrong column or a biased sample. [docs/METHOD.md](docs/METHOD.md) explains the rules, the limits and how this compares with related tools.

## Examples

Each folder has a script that downloads open data, an analysis and a check file.

| Folder | Field | Data | Needs |
|---|---|---|---|
| [examples/cells](examples/cells) | Health | 2,638 blood cells from 10x Genomics | `scanpy igraph leidenalg` |
| [examples/network](examples/network) | Society | 1,285 European organisations (EuroSiS, Gephi project) | `igraph` |
| [examples/splats](examples/splats) | Engineering | 20,000 splats of a 3D scan (Niantic spz project) | `igraph` |

```bash
pip install igraph
python examples/network/get_data.py
result-stability run examples/network/check.toml
```

The 3D example also takes your own 3D Gaussian splatting scene: `python examples/splats/get_data.py my_scene.ply`.

## Cite

See [CITATION.cff](CITATION.cff). Result Stability is free software under the [MIT licence](LICENSE).

Tooba Waqar, doctoral researcher at Tampere University.
