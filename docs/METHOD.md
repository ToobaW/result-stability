# Method

## The problem

Ordinary tests compare a result with the right answer. In research the right answer is usually unknown, which software engineering calls the oracle problem. An analysis can therefore run without an error and still be wrong, or be right only by luck.

Metamorphic testing avoids the need for a right answer. It changes the input in a way whose effect is known and checks that the output follows [1]. Stability, in the sense of Yu and Kumbier, asks whether a conclusion survives reasonable changes to data and method [2]. Negative controls ask whether a method finds something where there is nothing. Positive controls ask whether it finds something that is certainly there. Result Stability puts these ideas into one check that needs no change to the analysis itself.

## The changes

| Change | What happens to each run | Runs |
|---|---|---|
| **Must not matter** | | |
| Again | Nothing changes | 5 |
| Row order, column order | Rows or columns of the input are put in a random order | up to 20 |
| Names | Every name in the chosen columns gets a new random name, undone in the result | up to 20 |
| Threads | 1, 2 and 4 processor threads | 3 |
| Environment | Another time zone, language setting and hash seed | 4 |
| **Should matter little** | | |
| Seed | Another random seed | `runs` |
| Leave out | A random 5% of the rows are left out | `runs` |
| Last digits | Measured numbers change by about one part in a million | up to 20 |
| Choices | Another reasonable choice that you listed, such as another setting or another wording, one at a time | 1 for each |
| **Nothing to find** | | |
| Shuffle | The outcome is dealt out again at random, per row or per unit such as a patient | `runs` |
| **Something to find** | | |
| Plant | The outcome is shuffled, then one half gets a difference of one standard deviation in the measure (estimated from the middle half of the data) | `runs` |

Only one thing changes at a time, and all other runs keep the first seed. Before any change is judged, the input is written back unchanged. If that alone alters the result, changes to the file are not judged.

## Comparing results

- **Number:** the distance from the first run. Differences below one part in a million count as none.
- **Groups:** group names carry no meaning, so the groups of two runs are paired to agree on as many items as possible (the assignment problem). The distance is the share of items that are then in another group. The adjusted Rand index is reported as well.
- **Labels:** a label means the same in every run, so nothing is paired. The distance is the share of items with another label. Agreement with people is Cohen's kappa, averaged over the people, with a 95% bootstrap interval over the items.
- **Ranking:** Kendall's tau, rescaled so that 0 is the same order and 1 is the reverse.

An item is called stable when it keeps its group in at least 9 of 10 runs.

## Rules for the verdict

1. **Must not matter.** No effect is fine. If the analysis uses random numbers, the order of the rows can act like another seed, which is not a mistake. So the distances are compared with those caused by the seed alone (one-sided Mann-Whitney test). Only an effect that is larger, with p below 0.01, is a problem. If a run fails after a harmless change, that is a problem too.
2. **Should matter little.** These are never called mistakes. If the conclusion holds in fewer than 9 of 10 runs, or fewer than 9 of 10 items are stable, the report says that this belongs in the paper.
3. **Nothing to find.** For a rule such as `< 0.05`, about 5% of the shuffled data sets pass by chance. More than that (one-sided binomial test, p below 0.01) is a problem. For a score with a known chance level, the mean on shuffled data must not lie above it (one-sided t-test, p below 0.01, and by more than a tenth of the real gain).

4. **Something to find.** Small data can hide a real difference, and that is not the fault of the code. So the analysis is compared with a plain rank test on the same data sets. It is a problem when the rank test finds the planted difference in at least half of them and the analysis finds it less than half as often (one-sided Fisher test, p below 0.01).

Rules 1 to 3 were set before any test. Rule 4 was added after the first test below had shown that the check was blind to weak analyses. All four were fixed before the study on real tables, which is the one to judge the tool by: see [STUDY.md](STUDY.md).

## First test: twenty simulated cases

`mistakes/cases.py` holds twenty small analyses, each in a sound version and in a version with one well-known mistake. `mistakes/run.py` runs the same check on both and writes `mistakes/results.csv`.

It found 15 of 20 mistakes and raised no false alarms on the 20 sound versions.

| Mistake | Found | By |
|---|---|---|
| Chooses the best genes before splitting into training and test data | yes | shuffled data |
| Copies rare cases before splitting, so copies end up on both sides | yes | shuffled data |
| Puts scans of one patient in both training and test data | yes | shuffled data |
| Leaves the outcome among the inputs of the model | yes | shuffled data |
| Splits the data at random without setting the seed | yes | running it again |
| Predicts a day with an average that includes that day | yes | shuffled data |
| Counts cells as if each were a separate patient | yes | shuffled data |
| Uses a joined table in which each patient appears once per visit | yes | shuffled data |
| Tests 30 outcomes and reports the smallest p-value as it is | yes | shuffled data |
| Divides by n instead of the square root of n in the standard error | yes | shuffled data |
| Chooses a one-sided test after seeing the direction | **no** |  |
| Compares before and after as if they were different people | **no** |  |
| Sorts one column but not the other, so rows no longer match | yes | row order |
| Still has the limit of 30 rows that was used to try out the code | yes | row order |
| Turns region names into numbers and treats them as a scale | yes | new names |
| Takes the first item of an unordered set as the reference | yes | running it again |
| Sorts the doses 5, 10, 50 and 100 as text | **no** |  |
| Averages the code -999 that stands for a missing value | **no** |  |
| Mixes temperatures in Celsius and Fahrenheit | **no** |  |
| Trusts a single random start of k-means | yes | another seed |

The one-sided test doubles the share of false findings from 5% to 10%. That looks like chance in 100 runs. With 500 runs the tool reports it: 52 findings where 25 are expected.

The cases were chosen by hand and the data are simulated. The table shows which kinds of mistake the changes can reveal. It is not an estimate of how many mistakes the tool would find in real code.

## Limits

- The tool cannot see mistakes that none of its changes touch, such as a wrong column or a wrong unit used throughout.
- The planted difference works for p-values and an outcome with two values, so far.
- Pairing groups one to one counts a split group as movement, even when the split is sensible.
- Leaving out rows at random is not right for every design. For repeated measurements it can leave a patient with fewer visits.
- The distance depends on the first run. Another first run gives slightly different shares.

## Related tools

| Tool | What it is for | Difference |
|---|---|---|
| [GeMTest](https://tum-i4.github.io/gemtest-doc/) | Metamorphic tests of Python code, written by software testers | Here the changes are ready-made and the analysis can be in any language |
| [vflow](https://github.com/Yu-Group/veridical-flow) | Stability of judgement calls in a Python data science pipeline | Needs the pipeline to be written with it; looks at choices, not at mistakes |
| [scICE](https://doi.org/10.1038/s41467-025-60702-8) | Consistency of cell groups in single-cell data | Faster and more detailed, for that one purpose |
| [promptstability](https://www.cambridge.org/core/journals/political-science-research-and-methods/article/prompt-stability-scoring-for-text-annotation-with-large-language-models/2ED0A96EEF511F1A79C3F00F8BA126EB) | Stability of labels from a language model over repeated runs and similar prompts | Made for that one purpose; here wordings are one change among others, next to agreement with people |
| [Verificarlo](https://github.com/verificarlo/verificarlo) | Effect of rounding in compiled code | Goes deeper into the arithmetic; needs the code to be compiled with it |

None of the single ideas here is new. What this tool adds is one check for any analysis, a comparison of every effect with plain randomness, and a public record of what it misses.

## References

1. Kanewala U, Chen TY (2019). Metamorphic testing: a simple yet effective approach for testing scientific software. *Computing in Science & Engineering* 21(1), 66-72. https://par.nsf.gov/biblio/10136661
2. Yu B, Kumbier K (2020). Veridical data science. *PNAS* 117(8), 3920-3929. https://doi.org/10.1073/pnas.1901326117
3. Kapoor S, Narayanan A (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9), 100804. https://doi.org/10.1016/j.patter.2023.100804
4. Squair JW et al. (2021). Confronting false discoveries in single-cell differential expression. *Nature Communications* 12, 5692. https://doi.org/10.1038/s41467-021-25960-2
5. Ambroise C, McLachlan GJ (2002). Selection bias in gene extraction on the basis of microarray gene-expression data. *PNAS* 99(10), 6562-6566. https://doi.org/10.1073/pnas.102102699
6. Van Kuppevelt DE et al. (2021). Community membership consistency applied to corporate board interlock networks. *Journal of Computational Social Science*. https://doi.org/10.1007/s42001-021-00145-5
7. Traag VA, Waltman L, van Eck NJ (2019). From Louvain to Leiden: guaranteeing well-connected communities. *Scientific Reports* 9, 5233. https://doi.org/10.1038/s41598-019-41695-z
