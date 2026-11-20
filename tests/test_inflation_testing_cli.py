import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

import leakproof
from leakproof import LeakageError, SubjectKFold, assert_no_leakage, estimate_inflation
from leakproof.cli import main
from conftest import make_subject_data


def test_inflation_detected_when_identity_predicts_label(rng):
    X, y, g = make_subject_data(rng, n_subjects=20, label_per_subject=True, subject_shift=3.0)
    res = estimate_inflation(KNeighborsClassifier(5), X, y, groups=g, n_boot=500)
    assert res.leaky_score > 0.95
    assert res.inflation > 0.2 and res.ci_low > 0 and res.significant
    assert res.bootstrap_unit == "group"
    assert "inflation" in str(res)


def test_no_inflation_on_iid_data(rng):
    n = 800
    X = rng.normal(size=(n, 5))
    y = (X[:, 0] + rng.normal(size=n) > 0).astype(int)
    g = rng.integers(0, 20, n)  # groups carry no information
    res = estimate_inflation(LogisticRegression(), X, y, groups=g, n_boot=1000)
    assert abs(res.inflation) < 0.03
    assert res.ci_low <= 0 <= res.ci_high


@pytest.mark.parametrize("scoring", ["balanced_accuracy", "roc_auc", "f1_macro"])
def test_inflation_other_metrics(rng, scoring):
    X, y, g = make_subject_data(rng, n_subjects=10, label_per_subject=True)
    res = estimate_inflation(LogisticRegression(), X, y, groups=g, scoring=scoring, n_boot=200)
    assert res.n_boot > 100 and res.ci_low <= res.inflation <= res.ci_high


def test_inflation_needs_groups_or_safe_cv():
    with pytest.raises(ValueError):
        estimate_inflation(LogisticRegression(), np.zeros((20, 2)), np.repeat([0, 1], 10))


def test_assert_no_leakage(rng):
    X, y, g = make_subject_data(rng)
    with pytest.raises(LeakageError) as ei:
        assert_no_leakage(X, y, groups=g)
    assert ei.value.report.max_severity == "critical"
    rep = assert_no_leakage(X, y, groups=g, splitter=SubjectKFold(4))
    assert rep.ok


def test_pytest_plugin_fixture(rng, leakage_guard):
    X, y, g = make_subject_data(rng)
    leakage_guard(X, y, groups=g, splitter=SubjectKFold(4))
    with pytest.raises(AssertionError):
        leakage_guard(X, y, groups=g)


def test_cli_npz(tmp_path, rng, capsys):
    X, y, g = make_subject_data(rng)
    p = tmp_path / "data.npz"
    np.savez(p, X=X, y=y, subject=g)
    assert main(["audit", str(p), "--groups", "subject"]) == 1
    assert "group_overlap" in capsys.readouterr().out
    assert main(["audit", str(p), "--groups", "subject", "--splitter", "subject", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert main(["audit", str(p), "--groups", "missing"]) == 2


def test_cli_csv_with_folds(tmp_path, rng, capsys):
    X, y, g = make_subject_data(rng, n_subjects=6, per_subject=10, n_features=3)
    fold = g % 3
    p = tmp_path / "d.csv"
    rows = ["f0,f1,f2,label,patient,fold"] + [
        f"{a},{b},{c},{t},{s},{k}" for (a, b, c), t, s, k in zip(X, y, g, fold)
    ]
    p.write_text("\n".join(rows))
    rc = main(["audit", str(p), "--y", "label", "--groups", "patient", "--folds", "fold"])
    assert rc == 0, capsys.readouterr().out
    rc = main(["audit", str(p), "--y", "label", "--groups", "patient"])
    assert rc == 1


def test_version():
    assert leakproof.__version__ == "0.1.0"
