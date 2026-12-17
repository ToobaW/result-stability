# Contributing

The most useful contributions are analyses on which the tool is wrong: a mistake it misses, or a sound analysis it flags.

- **Report one:** open an issue with the check file, a small example of the data and what you expected.
- **Add one:** write a sound and a wrong version in `mistakes/cases.py`, then run `python mistakes/run.py`. Cases that the tool misses are welcome and stay in the table.
- **Change the code:** install with `pip install -e ".[test]"` and run `pytest`. Keep the rules in `verdict.py` and describe any change to them in `docs/METHOD.md`.
