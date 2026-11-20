import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from leakproof import (LeaveOneSessionOut, LeaveOneSubjectOut, PurgedKFold, SessionKFold,
                        SubjectKFold, make_groups)
from conftest import make_subject_data


@pytest.mark.parametrize("cls", [SubjectKFold, SessionKFold])
@pytest.mark.parametrize("shuffle", [False, True])
def test_group_kfold_never_splits_a_group(rng, cls, shuffle):
    X, y, g = make_subject_data(rng, n_subjects=11)
    seen = []
    for tr, te in cls(4, shuffle=shuffle, random_state=1).split(X, y, g):
        assert not set(g[tr]) & set(g[te])
        seen.append(te)
    allte = np.concatenate(seen)
    assert np.array_equal(np.sort(allte), np.arange(len(y)))  # each sample tested once


def test_group_kfold_balanced_sizes():
    g = np.repeat(np.arange(10), [50, 40, 30, 30, 20, 20, 10, 10, 5, 5])
    sizes = [len(te) for _, te in SubjectKFold(3).split(g, None, g)]
    assert max(sizes) - min(sizes) <= 30


def test_requires_groups():
    with pytest.raises(ValueError, match="groups"):
        list(SubjectKFold(3).split(np.zeros((10, 1))))
    with pytest.raises(ValueError, match="distinct"):
        list(SubjectKFold(5).split(np.zeros((10, 1)), None, np.repeat([0, 1], 5)))


def test_leave_one_out_variants(rng):
    X, y, g = make_subject_data(rng, n_subjects=5)
    for cls in (LeaveOneSubjectOut, LeaveOneSessionOut):
        folds = list(cls().split(X, y, g))
        assert len(folds) == 5 == cls().get_n_splits(groups=g)
        for tr, te in folds:
            assert len(set(g[te])) == 1 and g[te][0] not in set(g[tr])


def test_make_groups():
    out = make_groups(["a", "a", "b"], [1, 2, 1])
    assert list(out) == ["a/1", "a/2", "b/1"]
    with pytest.raises(ValueError):
        make_groups([1, 2], [1])


def test_sklearn_compatible(rng):
    X, y, g = make_subject_data(rng)
    s = cross_val_score(LogisticRegression(), X, y, groups=g, cv=SubjectKFold(4))
    assert len(s) == 4
    s = cross_val_score(LogisticRegression(), X, y, groups=g, cv=LeaveOneSubjectOut())
    assert len(s) == 12


@pytest.mark.parametrize("purge,embargo", [(0.0, 0.0), (1.0, 0.0), (1.0, 3.0)])
def test_purged_kfold_respects_gap(purge, embargo):
    starts = np.arange(300) * 0.5
    times = np.stack([starts, starts + 1.0], 1)
    X = np.zeros((300, 1))
    cv = PurgedKFold(5, purge=purge, embargo=embargo)
    for tr, te in cv.split(X, times=times):
        t0, t1 = times[te, 0].min(), times[te, 1].max()
        before = times[tr][times[tr, 0] < t0]
        after = times[tr][times[tr, 0] > t1]
        assert np.all(before[:, 1] < t0 - purge)
        assert np.all(after[:, 0] > t1 + purge + embargo)
        assert len(before) + len(after) == len(tr)
        assert not set(tr) & set(te)


def test_purged_kfold_index_time_and_constructor_times():
    X = np.zeros((50, 2))
    folds = list(PurgedKFold(5, purge=2).split(X))
    assert len(folds) == 5
    for tr, te in folds:
        assert np.min(np.abs(tr[:, None] - te[None, :])) > 2
    t = np.arange(50.0)
    f2 = list(PurgedKFold(5, purge=2, times=t).split(X))
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(folds, f2))
