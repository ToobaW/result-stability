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

*The test part has not been run yet.*
