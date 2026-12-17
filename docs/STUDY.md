# Study: which mistakes does the check find in real data?

## Question

How many analyses with a mistake does the check find, how often does it accuse a sound analysis, and what does each kind of check add to simply running the code again?

## Design

This is mutation testing: known mistakes are put into sound analyses, and a test is judged by how many it notices.

- **Tables.** Real public tables from [Rdatasets](https://github.com/vincentarelbundock/Rdatasets), chosen by fixed rules in `study/run.py`: a column with two values, at least four measures, 40 to 1,000 complete rows, at least 15 rows on each side. The same numbers in two packages count once. Nobody chose tables by hand.
- **Sound analyses.** A comparison of two groups (Welch's t-test from SciPy) and two predictions in cross-validation (naive Bayes and nearest neighbour from scikit-learn). The comparison is also run on tables with a code for missing values and with mixed units, handled correctly.
- **Mistakes.** Nine in the comparison and five in the prediction, listed in the results.
- **Found** means that the check reports at least one problem. Any problem reported for a sound analysis is a **false alarm**.
- **Intervals** are 95% bootstrap intervals that treat each table as one unit, because the analyses of one table are related.

A fifth of the tables (46) were used to build the study. The other 178 were set aside by a rule on their names and run once, after the rules of the check and this section had been committed. No rule was changed after the development part.

## Results

178 tables, 2,492 analyses with a mistake and 890 sound analyses (`study/test.csv`).

| Checks used | Mistakes found | False alarms |
|---|---|---|
| Run the code again | 6.9% (6.7 to 7.0) | 0.0% |
| Also change the order of rows and columns | 25.4% (24.8 to 26.0) | 0.0% |
| Also shuffle the outcome | 70.9% (70.0 to 71.9) | 0.6% (0.0 to 1.5) |
| **Also plant a difference** | **78.8% (77.7 to 79.9)** | **1.9% (0.8 to 3.3)** |

| Mistake | Analysis | Found |
|---|---|---|
| Copies rare cases before splitting the data | prediction | 100.0% |
| Leaves the outcome among the inputs | prediction | 100.0% |
| Tests a model on its training data | prediction | 100.0% |
| Splits the data without setting the seed | prediction | 96.1% |
| Still uses only the first 40 rows | prediction | 60.1% |
| A join copied every row | comparison | 100.0% |
| Wrong formula for the standard error | comparison | 100.0% |
| Still uses only the first 30 rows | comparison | 100.0% |
| Sorts one column but not the other | comparison | 100.0% |
| Tests many measures and reports the best | comparison | 91.0% |
| Averages the code -999 for missing values | comparison | 79.2% |
| Picks a one-sided test afterwards | comparison | 34.3% |
| Mixes two units | comparison | 28.1% |
| Corrects far too strictly | comparison | 14.0% |

The development part gave 79.2% found and 5.2% false alarms on 46 tables.

## What the results mean

- **Running code again is a weak test.** It notices only the one mistake that is itself random. Shuffling the outcome adds the most.
- **The planted difference has a price.** It finds 8 points more and causes 12 of the 17 false alarms. In those tables the t-test misses a difference that a rank test sees, which is worth knowing but is not a coding mistake.
- **Quiet mistakes stay hard.** A one-sided test chosen afterwards, mixed units and a correction that is too strict are mostly missed with 100 runs.

## Limits

- The mistakes were chosen and written by the author of the tool. Mistakes that other people make by accident may be harder to find.
- The share found depends on which mistakes are in the list, so 78.8% is a comparison between checks, not a promise for other code.
- The tables come from teaching and textbook collections. They are real data, but smaller and cleaner than much research data.
- The study covers comparisons and predictions, not groupings or rankings.

## Run it

```bash
pip install -e . pandas scikit-learn
python study/run.py get
python study/run.py test        # about an hour on two processor cores
python study/run.py summary
```
