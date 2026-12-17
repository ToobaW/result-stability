# Result Stability

Find out which research results survive changes that should not matter, such as the random seed or the order of the rows.

[**Try the demonstration**](https://toobaw.github.io/result-stability/) · [Method](docs/METHOD.md) · [Study on real data](docs/STUDY.md)

![A 3D scan of a bottle, blood cells and a network of organisations. A second colour marks what lands in another group when only the random seed changes.](docs/three-fields.png)

*The same method and data, run again with another random seed. Magenta, orange and red mark everything that lands in another group than in the first run.*

## Why

In research nobody knows the right answer in advance, so ordinary software tests do not work. An analysis can run without an error and still be wrong, or be right only by luck. This matters more now that AI assistants write much of the code: in a 2026 test, [476 of the 1,849 agent runs](https://arxiv.org/abs/2612.02482) that finished without an error gave a wrong result.

But we do know what should *not* change a result. Result Stability runs your analysis many times, changes one such thing at a time, and tells you what holds.

- **It works with any language.** If your analysis runs from the command line, it can be checked. Your code does not change.
- **It separates mistakes from chance.** If your analysis uses random numbers, an effect counts as a problem only when it is larger than that of a new random seed.
- **It looks for findings in nothing, and for misses.** It shuffles the outcome and checks that your analysis then finds nothing. It also plants a clear difference and checks that your analysis finds it.
- **It is ready for long analyses.** Runs are saved, can continue after an interruption and can be spread over a computing cluster.

## What it shows on real data

The same grouping method (Leiden, usual settings) in three fields. "Stable" means: in the same group in at least 9 of 10 runs.

| Field | What is grouped | Setting | Stable with another seed | Stable with 5% left out |
|---|---|---|---|---|
| Health | 2,638 blood cells | the tutorial's, 0.7 | 93% | 88% |
| Health | the same cells | the program's default, 1.0 | 71% | 52% |
| Society | 1,285 European organisations | 1.0 | 92% | 90% |
| Engineering | a 3D scan of a bottle, 20,000 points | 1.0 | 72% | 65% |
| Engineering | a 3D scan of a tree trunk, 20,000 points | 1.0 | 56% | 49% |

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
measure = "blood_pressure"   # a clear difference is added here, to check that it is found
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
result-stability slurm check.toml --tasks 20 --partition small --setup "source env/bin/activate" > job.sh
sbatch job.sh
result-stability report check.toml      # when the job is done
```

`--account`, `--time` and `--memory` set the rest. If the job is stopped, submit it again: only the missing runs are done. Both are [tested on a small Slurm cluster](tests/cluster) after every change to the code, and the report must be identical to one made without a cluster. On a test machine with two cores, the 294 runs of the network example took 139 seconds with one task and 87 with two.

On other systems, start `result-stability run check.toml --part 3/20 --no-report` yourself, once for each part.

## Sensitive data

The tool sends nothing over a network, so it can run where the data must stay. While a run is going, a changed copy of the input lies in the folder `check_runs`, and it is removed when the run ends. If a job is killed, a copy can remain until you run the check again or delete the folder. Saved results and `check_items.csv` hold the names of your items, so use codes instead of personal names. Your own analysis may still use a network.

## With an AI coding assistant or a test server

The command ends with 0 when nothing is wrong, 1 when it found a problem and 2 when the check could not run. `check_report.json` lists every finding with a plain explanation. An assistant can use it as an independent check before it calls an analysis finished.

## What it finds and what it misses

Fourteen common mistakes were put into analyses of 178 real public tables, 2,492 analyses in all. The rules were fixed before the test.

| Checks used | Mistakes found | Sound analyses accused |
|---|---|---|
| Run the code again | 7% | 0% |
| Also change the order of rows and columns | 25% | 0% |
| Also shuffle the outcome | 71% | 0.6% |
| **Also plant a difference** | **79%** | **1.9%** |

It finds leaks from test data, copied rows, misaligned rows and wrong standard errors almost every time. It mostly misses mixed units, a one-sided test chosen afterwards and a correction that is too strict. [docs/STUDY.md](docs/STUDY.md) has the design, all numbers and the limits.

A result can be stable and still be wrong. The tool does not see a wrong column, a biased sample or a wrong unit that is used throughout. [docs/METHOD.md](docs/METHOD.md) explains the rules, the limits and how this compares with related tools.

## Examples

Each folder has a check file, an analysis and a script that prepares open data. The bottle uses the scripts in `examples/splats`.

| Folder | Field | Data | Needs |
|---|---|---|---|
| [examples/cells](examples/cells) | Health | 2,638 blood cells from 10x Genomics | `scanpy igraph leidenalg` |
| [examples/network](examples/network) | Society | 1,285 European organisations (EuroSiS, Gephi project) | `igraph` |
| [examples/bottle](examples/bottle) | Engineering | 20,000 splats of a bottle, scanned by the author | `igraph` |
| [examples/splats](examples/splats) | Engineering | 20,000 splats of a tree trunk (Niantic spz project) | `igraph` |

```bash
pip install igraph
python examples/network/get_data.py
result-stability run examples/network/check.toml
```

The 3D example also takes your own 3D Gaussian splatting scene. The bottle shows how:

```bash
python examples/splats/get_data.py examples/bottle/bottle.ply examples/bottle/scene.ply
result-stability run examples/bottle/check.toml
```

## Cite

See [CITATION.cff](CITATION.cff). Result Stability is free software under the [MIT licence](LICENSE).

Tooba Waqar, doctoral researcher at Tampere University.
