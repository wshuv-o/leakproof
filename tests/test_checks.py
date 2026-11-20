"""Each detector must catch its planted leak and stay silent on a clean split."""
import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import leakproof
from leakproof import PurgedKFold, SubjectKFold, audit
from conftest import make_subject_data, make_windows


def names(rep, min_severity="info"):
    return {f.check for f in rep.filter(min_severity)}


# --- group overlap ----------------------------------------------------------
def test_group_overlap_planted(rng):
    X, y, g = make_subject_data(rng)
    rep = audit(X, y, groups=g, splitter=KFold(5, shuffle=True, random_state=0))
    f = rep.filter("critical", check="group_overlap")
    assert f and f[0].evidence["n_overlapping_groups"] == 12
    assert not rep.ok


def test_group_overlap_partial_leak_is_quantified(rng):
    X, y, g = make_subject_data(rng, n_subjects=10)
    folds = list(SubjectKFold(5).split(X, y, g))
    tr, te = folds[0]
    leak = te[: len(te) // 4]  # copy a quarter of one test fold into its train fold
    folds[0] = (np.concatenate([tr, leak]), te)
    rep = audit(X, y, groups=g, splitter=folds, checks=["group_overlap"])
    ev = rep.filter("critical")[0].evidence
    assert ev["folds_affected"] == [0]
    assert 0 < ev["mean_test_fraction_leaked"] < 0.2


@pytest.mark.parametrize("cv", [SubjectKFold(4), GroupKFold(4), leakproof.LeaveOneSubjectOut()])
def test_group_overlap_clean(rng, cv):
    X, y, g = make_subject_data(rng)
    rep = audit(X, y, groups=g, splitter=cv)
    assert "group_overlap" not in names(rep)
    assert rep.ok


def test_group_label_confound(rng):
    X, y, g = make_subject_data(rng, label_per_subject=True)
    leaky = audit(X, y, groups=g, checks=["group_overlap"])
    assert leaky.filter("high", check="group_label_confound")
    clean = audit(X, y, groups=g, splitter=SubjectKFold(4), checks=["group_overlap"])
    f = clean.filter("info", check="group_label_confound")
    assert f and f[0].severity == "info" and clean.ok


# --- temporal ---------------------------------------------------------------
def test_temporal_overlap_random_kfold(rng):
    X, y, t, rec = make_windows(rng)
    rep = audit(X, y, times=t, recordings=rec, splitter=KFold(5, shuffle=True, random_state=0),
                checks=["temporal"])
    f = rep.filter("critical", check="temporal_overlap")
    assert f and f[0].evidence["fraction"] > 0.9


def test_temporal_contiguous_kfold_boundary_overlap(rng):
    X, y, t, rec = make_windows(rng, n_rec=1, n_win=500)
    rep = audit(X, y, times=t, splitter=KFold(5), checks=["temporal"])
    f = rep.filter("info", check="temporal_overlap")
    assert f and f[0].severity == "high" and f[0].evidence["fraction"] < 0.05


def test_temporal_purged_is_clean(rng):
    X, y, t, rec = make_windows(rng, n_rec=1, n_win=500)
    rep = audit(X, y, times=t, splitter=PurgedKFold(5, purge=1.0, times=t), checks=["temporal"])
    assert len(rep) == 0


def test_temporal_split_by_recording_is_clean(rng):
    X, y, t, rec = make_windows(rng, n_rec=4)  # clocks overlap across recordings
    rep = audit(X, y, groups=rec, times=t, splitter=SubjectKFold(4), checks=["temporal"])
    assert len(rep) == 0


def test_temporal_adjacency_point_series(rng):
    n = 1000
    t = np.arange(n, dtype=float)
    X = rng.normal(size=(n, 3)).cumsum(0)
    y = X[:, 0] + rng.normal(size=n)
    rep = audit(X, y, times=t, splitter=KFold(5, shuffle=True, random_state=0), checks=["temporal"])
    assert rep.filter("high", check="temporal_adjacency")
    rep2 = audit(X, y, times=t, splitter=TimeSeriesSplit(5), checks=["temporal"])
    f = rep2.filter("info", check="temporal_adjacency")
    assert f and f[0].severity == "low"  # only the block boundary
    rep3 = audit(X, y, times=t, splitter=PurgedKFold(5, purge=1.0), checks=["temporal"])
    assert len(rep3) == 0


def test_temporal_duplicate_timestamps_count_as_overlap():
    t = np.repeat(np.arange(100.0), 2)
    X = np.zeros((200, 1))
    rep = audit(X, times=t, splitter=KFold(4, shuffle=True, random_state=0), checks=["temporal"])
    assert rep.filter("high", check="temporal_overlap")


# --- duplicates -------------------------------------------------------------
def test_exact_duplicates_planted(rng):
    X = rng.normal(size=(500, 10))
    X = np.vstack([X, X[:50]])  # 10% copies
    rep = audit(X, splitter=KFold(5, shuffle=True, random_state=0), checks=["duplicates"])
    f = rep.filter("high", check="exact_duplicates")
    assert f and f[0].evidence["n_duplicate_rows_in_dataset"] == 50
    assert not rep.filter("info", check="near_duplicates")


def test_near_duplicates_planted(rng):
    X = rng.normal(size=(500, 10))
    X = np.vstack([X, X[:50] + rng.normal(scale=1e-6, size=(50, 10))])  # jittered copies
    rep = audit(X, splitter=KFold(5, shuffle=True, random_state=0), checks=["duplicates"])
    assert not rep.filter("info", check="exact_duplicates")
    f = rep.filter("medium", check="near_duplicates")
    assert f and 0.03 < f[0].evidence["fraction"] < 0.15


def test_duplicates_grouped_correctly_is_clean(rng):
    X = rng.normal(size=(500, 10))
    X = np.vstack([X, X[:50]])
    g = np.concatenate([np.arange(500), np.arange(50)])  # copies share a group
    rep = audit(X, groups=g, splitter=SubjectKFold(5), checks=["duplicates", "group_overlap"])
    assert len(rep) == 0


@pytest.mark.parametrize("d", [5, 20, 100])
def test_duplicates_clean_continuous(rng, d):
    X = rng.normal(size=(2000, d))
    rep = audit(X, splitter=KFold(5, shuffle=True, random_state=0), checks=["duplicates"])
    assert len(rep) == 0


# --- preprocessing ----------------------------------------------------------
def _raw(rng, n=300, d=30):
    X = rng.normal(loc=5, scale=3, size=(n, d))
    y = (X[:, 0] + rng.normal(size=n) > 5).astype(int)
    return X, y


def test_scaler_fitted_on_full_data(rng):
    X, y = _raw(rng)
    pipe = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    rep = audit(X, y, pipeline=pipe, checks=["preprocessing"])
    f = rep.filter("medium", check="preprocessing_fit_on_full_data")
    assert f and f[0].severity == "medium"


def test_selector_fitted_on_full_data_is_critical(rng):
    X, y = _raw(rng)
    sel = SelectKBest(f_classif, k=5).fit(X, y)
    rep = audit(X, y, pipeline=sel, checks=["preprocessing"])
    assert rep.filter("critical", check="preprocessing_fit_on_full_data")


def test_pca_fitted_on_full_data(rng):
    X, y = _raw(rng)
    pipe = make_pipeline(StandardScaler(), PCA(5), LogisticRegression()).fit(X, y)
    rep = audit(X, y, pipeline=pipe, checks=["preprocessing"])
    steps = {f.message.split("'")[1] for f in rep.filter("medium")}
    assert steps == {"standardscaler", "pca"}


def test_preprocessing_fitted_on_train_fold_is_clean(rng):
    X, y = _raw(rng)
    folds = list(KFold(5, shuffle=True, random_state=0).split(X))
    tr = folds[2][0]
    pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=5), LogisticRegression())
    pipe.fit(X[tr], y[tr])
    rep = audit(X, y, pipeline=pipe, splitter=folds, checks=["preprocessing"])
    assert len(rep) == 0


def test_unfitted_pipeline_is_clean(rng):
    X, y = _raw(rng)
    pipe = make_pipeline(StandardScaler(), PCA(5), LogisticRegression())
    assert len(audit(X, y, pipeline=pipe, checks=["preprocessing"])) == 0


@pytest.mark.parametrize("scaler", [StandardScaler(), MinMaxScaler()])
def test_globally_scaled_X(rng, scaler):
    X, y = _raw(rng)
    rep = audit(scaler.fit_transform(X), y, checks=["preprocessing"])
    assert rep.filter("low", check="global_scaling")
    assert len(audit(X, y, checks=["preprocessing"])) == 0


# --- label probe ------------------------------------------------------------
def test_label_probe_planted_classification(rng):
    X = rng.normal(size=(600, 20))
    y = rng.integers(0, 4, 600)
    X[:, 7] = y * 10 + rng.normal(scale=0.1, size=600)  # target-derived column
    rep = audit(X, y, checks=["label_probe"])
    f = rep.filter("high", check="label_probe")
    assert f and f[0].evidence["columns"] == [7]


def test_label_probe_planted_regression(rng):
    X = rng.normal(size=(400, 10))
    y = X[:, 0] + rng.normal(size=400)
    X[:, 3] = np.exp(y)  # monotone transform of the target
    rep = audit(X, y, checks=["label_probe"])
    assert rep.filter("high", check="label_probe")[0].evidence["columns"] == [3]


def test_label_probe_clean(rng):
    X = rng.normal(size=(600, 20))
    y = (X[:, 0] + X[:, 1] + rng.normal(size=600) > 0).astype(int)  # learnable, not trivial
    assert len(audit(X, y, checks=["label_probe"])) == 0


# --- report / api -----------------------------------------------------------
def test_report_api(rng):
    X, y, g = make_subject_data(rng)
    rep = audit(X, y, groups=g)
    d = rep.to_dict()
    assert d["ok"] is False and d["max_severity"] == "critical"
    assert '"group_overlap"' in rep.to_json()
    assert "LEAKAGE DETECTED" in str(rep)
    assert rep.meta["n_folds"] == 5
    assert "temporal" in rep.checks_skipped


def test_unknown_check_rejected():
    with pytest.raises(ValueError):
        audit(np.zeros((10, 2)), checks=["nope"])


def test_3d_input_is_flattened(rng):
    X = rng.normal(size=(40, 3, 50))
    rep = audit(X, checks=["duplicates"])
    assert rep.meta["n_features"] == 150
