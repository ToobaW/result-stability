# Changelog

## 0.2.1

- Fixed: the plan depended on the number of processors, so a check spread over different machines could never be finished.
- Fixed: by default, a run on a cluster uses only the processor cores that it was given.
- The job script takes an account, a partition, a time, a memory limit and a command to run first.
- New automatic test on a small Slurm cluster, including a job that is stopped on the way.

## 0.2.0

- New check: a planted difference shows when an analysis is too weak to find what a simple test finds.
- Study on real public tables with fixed rules, a separate test part and a comparison with running the code again ([docs/STUDY.md](docs/STUDY.md)).
- Python functions can be checked directly with `runner.run(check, call=function)`.

## 0.1.0

First version: ten kinds of change, three kinds of result, reports, saved runs, cluster jobs, three worked examples and a test on twenty known mistakes.
