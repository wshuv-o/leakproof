"""How much did leakage inflate my score?  :func:`estimate_inflation`."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from ._utils import as_1d, materialize_folds, splitter_name

__all__ = ["estimate_inflation", "InflationResult", "out_of_fold_predict"]

_METRICS = {
    # name: (needs, higher_is_better)
    "accuracy": ("predict", True),
    "balanced_accuracy": ("predict", True),
    "f1_macro": ("predict", True),
    "roc_auc": ("score", True),
    "r2": ("predict", True),
    "neg_mean_absolute_error": ("predict", True),
}


def _metric_fn(scoring: Union[str, Callable]) -> Tuple[Callable, str]:
    from sklearn import metrics as m

    if callable(scoring):
        return scoring, "predict"
    if scoring not in _METRICS:
        raise ValueError(f"scoring must be one of {sorted(_METRICS)} or a callable(y_true, y_pred)")
    needs = _METRICS[scoring][0]
    fns = {
        "accuracy": m.accuracy_score,
        "balanced_accuracy": m.balanced_accuracy_score,
        "f1_macro": lambda a, b: m.f1_score(a, b, average="macro"),
        "roc_auc": m.roc_auc_score,
        "r2": m.r2_score,
        "neg_mean_absolute_error": lambda a, b: -m.mean_absolute_error(a, b),
    }
    return fns[scoring], needs


@dataclass
class InflationResult:
    """Leaky vs. leakage-safe score of the same pipeline, with a bootstrap CI on the gap."""

    scoring: str
    leaky_score: float
    safe_score: float
    inflation: float
    ci_low: float
    ci_high: float
    ci_level: float
    n_boot: int
    bootstrap_unit: str
    leaky_fold_scores: List[float] = field(default_factory=list)
    safe_fold_scores: List[float] = field(default_factory=list)
    leaky_splitter: str = ""
    safe_splitter: str = ""

    @property
    def significant(self) -> bool:
        """True if the CI on the inflation excludes zero."""
        return self.ci_low > 0 or self.ci_high < 0

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["significant"] = self.significant
        return d

    def __str__(self) -> str:
        pct = self.scoring in ("accuracy", "balanced_accuracy", "f1_macro", "roc_auc")
        f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.4f}")
        unit = " pp" if pct else ""
        return (
            f"{self.scoring}: leaky {f(self.leaky_score)} vs safe {f(self.safe_score)} -> "
            f"inflation {f(self.inflation)}{unit} "
            f"[{int(self.ci_level * 100)}% CI {f(self.ci_low)} to {f(self.ci_high)}{unit}; "
            f"{self.bootstrap_unit} bootstrap, n={self.n_boot}]"
        )


def out_of_fold_predict(estimator: Any, X: Any, y: np.ndarray, folds, needs: str = "predict",
                        fit_params: Optional[dict] = None, n_jobs: Optional[int] = None):
    """Fit a fresh clone per fold and return pooled out-of-fold predictions.

    Returns ``(pred, covered_mask, fold_preds)``; samples never in a test fold are masked out,
    samples in several test folds keep the last prediction.
    """
    from joblib import Parallel, delayed
    from sklearn.base import clone

    fit_params = fit_params or {}
    X = np.asarray(X) if not hasattr(X, "iloc") else X

    def one(tr, te):
        est = clone(estimator)
        Xtr = X.iloc[tr] if hasattr(X, "iloc") else X[tr]
        Xte = X.iloc[te] if hasattr(X, "iloc") else X[te]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            est.fit(Xtr, y[tr], **fit_params)
        if needs == "score":
            if hasattr(est, "predict_proba"):
                p = est.predict_proba(Xte)
                p = p[:, 1] if p.shape[1] == 2 else p
            else:
                p = est.decision_function(Xte)
        else:
            p = est.predict(Xte)
        return te, np.asarray(p)

    outs = Parallel(n_jobs=n_jobs)(delayed(one)(tr, te) for tr, te in folds)
    first = outs[0][1]
    pred = np.empty((len(y),) + first.shape[1:], dtype=first.dtype)
    covered = np.zeros(len(y), dtype=bool)
    for te, p in outs:
        pred[te] = p
        covered[te] = True
    return pred, covered, outs


def estimate_inflation(
    estimator: Any,
    X: Any,
    y: Any,
    *,
    groups: Any = None,
    leaky_cv: Any = None,
    safe_cv: Any = None,
    scoring: Union[str, Callable] = "accuracy",
    n_boot: int = 2000,
    ci: float = 0.95,
    bootstrap_groups: Any = None,
    fit_params: Optional[dict] = None,
    n_jobs: Optional[int] = None,
    random_state: int = 0,
) -> InflationResult:
    """Run the same pipeline under a leaky and a leakage-safe split and report the gap.

    Both schemes produce pooled out-of-fold predictions for every sample. The gap
    ``score(leaky) - score(safe)`` gets a percentile confidence interval from a *paired*
    bootstrap that resamples whole groups (subjects) by default, because samples from one
    subject are not independent.

    Parameters
    ----------
    estimator : unfitted sklearn estimator / Pipeline
    groups : subject / patient ids. Used by ``safe_cv`` and as the bootstrap unit.
    leaky_cv : splitter, default ``KFold(5, shuffle=True)`` - what was (wrongly) used.
    safe_cv : splitter, default ``SubjectKFold(5)`` (needs ``groups``).
    scoring : "accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "r2",
        "neg_mean_absolute_error" or a callable ``(y_true, y_pred) -> float``.
    bootstrap_groups : override the bootstrap unit (defaults to ``groups``; else samples).
    """
    from sklearn.model_selection import KFold

    from .splitters import SubjectKFold

    y = np.asarray(y)
    n = len(y)
    g = as_1d(groups, n, "groups")
    if leaky_cv is None:
        leaky_cv = KFold(5, shuffle=True, random_state=random_state)
    if safe_cv is None:
        if g is None:
            raise ValueError("pass groups= (or an explicit safe_cv=) so a leakage-safe split can be made")
        safe_cv = SubjectKFold(n_splits=min(5, len(np.unique(g))))
    metric, needs = _metric_fn(scoring)
    Xa = X if hasattr(X, "iloc") else np.asarray(X)
    Xshape = np.empty((n, 1))
    leaky_folds = materialize_folds(leaky_cv, Xshape, y, g)
    safe_folds = materialize_folds(safe_cv, Xshape, y, g)

    p_leak, c_leak, outs_leak = out_of_fold_predict(estimator, Xa, y, leaky_folds, needs, fit_params, n_jobs)
    p_safe, c_safe, outs_safe = out_of_fold_predict(estimator, Xa, y, safe_folds, needs, fit_params, n_jobs)
    mask = c_leak & c_safe
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        raise ValueError("the two splitters never test the same samples")

    def fold_scores(outs):
        s = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for te, p in outs:
                try:
                    s.append(float(metric(y[te], p)))
                except ValueError:  # e.g. roc_auc on a single-class fold
                    s.append(float("nan"))
        return s

    leaky = float(metric(y[idx], p_leak[idx]))
    safe = float(metric(y[idx], p_safe[idx]))

    bg = as_1d(bootstrap_groups, n, "bootstrap_groups")
    if bg is None:
        bg = g
    unit = "group" if bg is not None else "sample"
    rng = np.random.default_rng(random_state)
    if bg is None:
        cl = np.arange(idx.size)
    else:
        cl = np.unique(bg[idx], return_inverse=True)[1]
    n_cl = cl.max() + 1
    deltas = np.empty(n_boot)
    fast = scoring == "accuracy"
    if fast:
        hit_l = (p_leak[idx] == y[idx]).astype(float)
        hit_s = (p_safe[idx] == y[idx]).astype(float)
        cnt = np.bincount(cl, minlength=n_cl).astype(float)
        sl = np.bincount(cl, weights=hit_l, minlength=n_cl)
        ss = np.bincount(cl, weights=hit_s, minlength=n_cl)
        for b0 in range(0, n_boot, 500):
            m = min(500, n_boot - b0)
            W = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=m).astype(float)
            tot = W @ cnt
            deltas[b0:b0 + m] = (W @ sl - W @ ss) / tot
    else:
        members = [np.flatnonzero(cl == k) for k in range(n_cl)]
        b = 0
        tries = 0
        while b < n_boot and tries < n_boot * 5:
            tries += 1
            pick = rng.integers(0, n_cl, n_cl)
            ii = idx[np.concatenate([members[k] for k in pick])]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    deltas[b] = metric(y[ii], p_leak[ii]) - metric(y[ii], p_safe[ii])
            except ValueError:  # e.g. single class in a resample for roc_auc
                continue
            b += 1
        deltas = deltas[:b]
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(deltas, [alpha, 1 - alpha])
    return InflationResult(
        scoring=scoring if isinstance(scoring, str) else getattr(scoring, "__name__", "custom"),
        leaky_score=leaky,
        safe_score=safe,
        inflation=leaky - safe,
        ci_low=float(lo),
        ci_high=float(hi),
        ci_level=ci,
        n_boot=int(len(deltas)),
        bootstrap_unit=unit,
        leaky_fold_scores=fold_scores(outs_leak),
        safe_fold_scores=fold_scores(outs_safe),
        leaky_splitter=splitter_name(leaky_cv),
        safe_splitter=splitter_name(safe_cv),
    )
