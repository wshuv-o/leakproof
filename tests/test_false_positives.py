"""False-positive behaviour on *clean* splits, over many random datasets.

We assert no finding at severity >= medium on clean data. Lower-severity notes are allowed
and are measured by benchmarks/false_positive_rate.py (numbers reported in the README).
"""
import numpy as np
import pytest
from sklearn.model_selection import KFold

from leakproof import PurgedKFold, SubjectKFold, audit


@pytest.mark.parametrize("seed", range(15))
def test_clean_grouped_data_never_flags_medium(seed):
    rng = np.random.default_rng(seed)
    n_sub = int(rng.integers(6, 20))
    per = int(rng.integers(10, 60))
    d = int(rng.integers(2, 60))
    g = np.repeat(np.arange(n_sub), per)
    X = rng.normal(size=(len(g), d)) + rng.normal(size=(n_sub, d))[g]
    y = rng.integers(0, 2, len(g))
    rep = audit(X, y, groups=g, splitter=SubjectKFold(min(5, n_sub), shuffle=True, random_state=seed))
    assert not rep.has_leakage("medium"), str(rep)


@pytest.mark.parametrize("seed", range(10))
def test_clean_iid_data_never_flags_medium(seed):
    rng = np.random.default_rng(100 + seed)
    n = int(rng.integers(100, 3000))
    d = int(rng.integers(3, 80))
    X = rng.normal(size=(n, d))
    y = (X[:, 0] + rng.normal(size=n) > 0).astype(int)
    rep = audit(X, y, splitter=KFold(5, shuffle=True, random_state=seed))
    assert not rep.has_leakage("medium"), str(rep)


@pytest.mark.parametrize("seed", range(5))
def test_clean_time_series_never_flags_medium(seed):
    rng = np.random.default_rng(200 + seed)
    n = 1500
    starts = np.arange(n) * 0.25
    t = np.stack([starts, starts + 1.0], 1)
    X = rng.normal(size=(n, 8))
    y = rng.integers(0, 2, n)
    rep = audit(X, y, times=t, splitter=PurgedKFold(5, purge=1.0, times=t))
    assert not rep.has_leakage("medium"), str(rep)
