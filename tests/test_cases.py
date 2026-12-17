"""The sound versions of the twenty analyses must be sound, so their statistics are checked against SciPy."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent / "mistakes"))
import cases  # noqa: E402


@pytest.mark.parametrize("t, df", [(0, 5), (0.3, 3.7), (2.1, 58), (-4.5, 12), (30, 100)])
def test_t_distribution(t, df):
    assert cases.t_two_sided(t, df) == pytest.approx(2 * stats.t.sf(abs(t), df), rel=1e-9)


@pytest.mark.parametrize("f, d1, d2", [(0.2, 5, 144), (1.7, 5, 144), (9.1, 2, 10)])
def test_f_distribution(f, d1, d2):
    assert cases.f_upper(f, d1, d2) == pytest.approx(stats.f.sf(f, d1, d2), rel=1e-9)


def test_welch():
    g = np.random.default_rng(0)
    a, b = g.normal(0, 1, 20), g.normal(0.5, 3, 35)
    assert cases.welch(a, b) == pytest.approx(stats.ttest_ind(a, b, equal_var=False).pvalue, rel=1e-9)


def test_both_versions_of_all_twenty_cases_run():
    assert len(cases.CASES) == 20
    for name, case in cases.CASES.items():
        rows = [{k: str(v) for k, v in row.items()} for row in case["make"](np.random.default_rng(1))]
        sound, wrong = (case["run"](rows, 0, version) for version in (False, True))
        # These two mistakes are random, so now and then they give the sound result.
        assert sound != wrong or name in {"split_without_seed", "order_of_a_set"}
