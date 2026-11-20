"""Individual leakage detectors.

Every ``check_*`` function takes materialised folds (a list of ``(train_idx, test_idx)``)
and returns a list of :class:`~leakproof.Finding`. They can be used on their own, but most
users call :func:`leakproof.audit`, which runs all applicable checks.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ._report import Finding
from ._utils import Fold

__all__ = [
    "check_group_overlap",
    "check_temporal",
    "check_duplicates",
    "check_preprocessing",
    "check_label_probe",
]


# ---------------------------------------------------------------------------
# 1. group / subject overlap
# ---------------------------------------------------------------------------
def check_group_overlap(
    groups: np.ndarray, folds: Sequence[Fold], y: Optional[np.ndarray] = None, name: str = "group"
) -> List[Finding]:
    """Flag folds where the same group (subject, session, patient...) is in train and test."""
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    affected = []
    overlapping = set()
    test_frac = []
    for k, (tr, te) in enumerate(folds):
        in_train = np.zeros(len(uniq), dtype=bool)
        in_train[inv[tr]] = True
        te_hit = in_train[inv[te]]
        if te_hit.any():
            affected.append(k)
            overlapping.update(np.unique(inv[te][te_hit]).tolist())
        test_frac.append(float(te_hit.mean()) if len(te) else 0.0)

    findings: List[Finding] = []
    constant = _labels_constant_within_groups(inv, y)

    if affected:
        frac = float(np.mean(test_frac))
        msg = (
            f"{len(overlapping)} of {len(uniq)} {name}s appear in both train and test "
            f"({frac:.0%} of test samples have their {name} in the training fold)"
        )
        findings.append(
            Finding(
                check="group_overlap",
                severity="critical",
                message=msg,
                evidence={
                    "folds_affected": affected,
                    "n_overlapping_groups": len(overlapping),
                    "n_groups": int(len(uniq)),
                    "mean_test_fraction_leaked": frac,
                    "example_groups": [str(uniq[i]) for i in sorted(overlapping)[:5]],
                },
                fix=(
                    f"split by {name}: leakproof.SubjectKFold / LeaveOneSubjectOut, or "
                    "sklearn GroupKFold with groups=<id per sample>"
                ),
            )
        )
    if constant is not None and constant >= 0.95:
        sev = "high" if affected else "info"
        findings.append(
            Finding(
                check="group_label_confound",
                severity=sev,
                message=(
                    f"the label is constant within {constant:.0%} of {name}s, so a model can "
                    f"score by recognising the {name} rather than the condition"
                    + ("" if affected else " (harmless under the current split)")
                ),
                evidence={"fraction_groups_single_label": constant},
                fix=f"keep every {name} on one side of the split; report {name}-level metrics",
            )
        )
    return findings


def _labels_constant_within_groups(inv: np.ndarray, y: Optional[np.ndarray]) -> Optional[float]:
    if y is None or not _is_classification(y):
        return None
    n_groups = inv.max() + 1
    sizes = np.bincount(inv, minlength=n_groups)
    multi = sizes >= 2
    if multi.sum() < 2:
        return None
    _, yi = np.unique(y, return_inverse=True)
    pairs = np.unique(np.stack([inv, yi], 1), axis=0)
    n_labels = np.bincount(pairs[:, 0], minlength=n_groups)
    if len(np.unique(yi)) < 2:
        return None
    return float(np.mean(n_labels[multi] == 1))


# ---------------------------------------------------------------------------
# 2. temporal overlap / adjacency
# ---------------------------------------------------------------------------
def check_temporal(
    times: np.ndarray,
    folds: Sequence[Fold],
    recordings: Optional[np.ndarray] = None,
    adjacency: Optional[float] = None,
) -> List[Finding]:
    """Flag test windows that overlap, or sit right next to, training windows in time.

    Parameters
    ----------
    times : (n, 2) array of ``[start, end]``
    recordings : optional per-sample recording id; times are only compared within a recording.
    adjacency : distance under which a non-overlapping train window counts as "adjacent".
        Defaults to the median window length, or the median sampling step for point data.
    """
    n = times.shape[0]
    rec = np.zeros(n, dtype=np.int64) if recordings is None else np.unique(recordings, return_inverse=True)[1]
    if adjacency is None:
        adjacency = _default_adjacency(times, rec)

    n_test = 0
    n_overlap = 0
    n_adjacent = 0
    folds_overlap, folds_adjacent = [], []
    for k, (tr, te) in enumerate(folds):
        n_test += len(te)
        ov_k, adj_k = _fold_temporal(times, rec, np.asarray(tr), np.asarray(te), adjacency)
        n_overlap += ov_k
        n_adjacent += adj_k
        if ov_k:
            folds_overlap.append(k)
        if adj_k:
            folds_adjacent.append(k)

    findings: List[Finding] = []
    if n_overlap:
        frac = n_overlap / max(n_test, 1)
        findings.append(
            Finding(
                check="temporal_overlap",
                severity="critical" if frac >= 0.05 else "high",
                message=(
                    f"{_pct(frac)} of test windows overlap in time with a training window "
                    "(shared raw samples on both sides of the split)"
                ),
                evidence={"n_test_overlapping": int(n_overlap), "n_test": int(n_test),
                          "fraction": frac, "folds_affected": folds_overlap},
                fix=(
                    "split by trial/recording (SessionKFold) or use "
                    "leakproof.PurgedKFold(purge=<window length>) so no window straddles the split"
                ),
            )
        )
    if n_adjacent:
        frac = n_adjacent / max(n_test, 1)
        sev = "high" if frac >= 0.5 else "medium" if frac >= 0.05 else "low"
        findings.append(
            Finding(
                check="temporal_adjacency",
                severity=sev,
                message=(
                    f"{_pct(frac)} of test samples have a training sample within {adjacency:.4g} "
                    "time units (autocorrelation leaks across the split)"
                ),
                evidence={"n_test_adjacent": int(n_adjacent), "n_test": int(n_test),
                          "fraction": frac, "adjacency_threshold": float(adjacency),
                          "folds_affected": folds_adjacent},
                fix="use blocked time splits with a gap: leakproof.PurgedKFold(purge=..., embargo=...)",
            )
        )
    return findings


def _pct(frac: float) -> str:
    return "<0.1%" if 0 < frac < 0.001 else f"{frac:.1%}"


def _default_adjacency(times: np.ndarray, rec: np.ndarray) -> float:
    dur = times[:, 1] - times[:, 0]
    if np.any(dur > 0):
        return float(np.median(dur[dur > 0]))
    steps = []
    for r in np.unique(rec):
        s = np.sort(times[rec == r, 0])
        d = np.diff(s)
        d = d[d > 0]
        if d.size:
            steps.append(d)
    if not steps:
        return 0.0
    return float(np.median(np.concatenate(steps)))


def _fold_temporal(times, rec, tr, te, adjacency):
    """Count test samples overlapping / adjacent to any train sample of the same recording.

    Overlap: a train window ``[s', e']`` with ``s' < e`` and ``e' > s`` (open intervals, so
    back-to-back windows are *adjacent*, not overlapping), or an identical start time.
    """
    ov = adj = 0
    tr_rec = rec[tr]
    order_tr = np.argsort(tr_rec, kind="stable")
    tr_sorted = tr[order_tr]
    tr_rec_sorted = tr_rec[order_tr]
    te_rec = rec[te]
    for r in np.unique(te_rec):
        lo, hi = np.searchsorted(tr_rec_sorted, [r, r + 1])
        if hi <= lo:
            continue
        tri = tr_sorted[lo:hi]
        tei = te[te_rec == r]
        s_tr, e_tr = times[tri, 0], times[tri, 1]
        o = np.argsort(s_tr, kind="stable")
        s_tr, e_tr = s_tr[o], e_tr[o]
        prefmax_end = np.maximum.accumulate(e_tr)
        s_te, e_te = times[tei, 0], times[tei, 1]
        k = np.searchsorted(s_tr, e_te, side="left")  # train windows with s' < e
        max_end_before = np.where(k > 0, prefmax_end[np.maximum(k - 1, 0)], -np.inf)
        i = np.minimum(np.searchsorted(s_tr, s_te, side="left"), len(s_tr) - 1)
        same_start = s_tr[i] == s_te
        overlap = (max_end_before > s_te) | same_start
        gap_before = s_te - max_end_before  # >= 0 whenever there is no overlap
        nxt_start = np.where(k < len(s_tr), s_tr[np.minimum(k, len(s_tr) - 1)], np.inf)
        gap_after = nxt_start - e_te
        gap = np.minimum(gap_before, gap_after)
        adjacent = (~overlap) & (gap <= adjacency)
        ov += int(overlap.sum())
        adj += int(adjacent.sum())
    return ov, adj


# ---------------------------------------------------------------------------
# 3. exact and near duplicates
# ---------------------------------------------------------------------------
def check_duplicates(
    X: np.ndarray,
    folds: Sequence[Fold],
    near_rtol: float = 1e-3,
    max_queries: int = 5000,
    max_train: int = 50000,
    random_state: int = 0,
) -> List[Finding]:
    """Flag test samples that are exact (hash) or near (nearest-neighbour) copies of train samples.

    Near duplicates are pairs closer than ``near_rtol`` times the median distance between
    random pairs, after robust per-feature scaling.
    """
    rng = np.random.default_rng(random_state)
    X = np.ascontiguousarray(X, dtype=float)
    n = X.shape[0]
    row_ids = _row_hash_ids(X)

    n_test = n_exact = 0
    exact_folds = []
    for k, (tr, te) in enumerate(folds):
        hit = np.isin(row_ids[te], row_ids[tr])
        n_test += len(te)
        if hit.any():
            n_exact += int(hit.sum())
            exact_folds.append(k)

    findings: List[Finding] = []
    if n_exact:
        frac = n_exact / max(n_test, 1)
        findings.append(
            Finding(
                check="exact_duplicates",
                severity="high" if frac >= 0.01 else "medium",
                message=f"{frac:.1%} of test samples are byte-identical to a training sample",
                evidence={"n_test_duplicates": n_exact, "n_test": n_test, "fraction": frac,
                          "folds_affected": exact_folds,
                          "n_duplicate_rows_in_dataset": int(n - len(np.unique(row_ids)))},
                fix="deduplicate before splitting, or put all copies in one group (groups=row hash)",
            )
        )

    # --- near duplicates
    if X.shape[1] == 0 or n < 3:
        return findings
    Z = _robust_scale(X)
    m = min(2000, n * (n - 1) // 2)
    a = rng.integers(0, n, m)
    b = rng.integers(0, n, m)
    keep = a != b
    pair_d = np.linalg.norm(Z[a[keep]] - Z[b[keep]], axis=1)
    scale = float(np.median(pair_d)) if pair_d.size else 0.0
    if scale <= 0:
        return findings
    thr = near_rtol * scale

    from sklearn.neighbors import NearestNeighbors

    n_q = n_near = 0
    near_folds = []
    subsampled = False
    for k, (tr, te) in enumerate(folds):
        tr = np.asarray(tr)
        te = np.asarray(te)
        if len(tr) == 0 or len(te) == 0:
            continue
        if len(tr) > max_train:
            tr = rng.choice(tr, max_train, replace=False)
            subsampled = True
        q = te if len(te) <= max_queries else rng.choice(te, max_queries, replace=False)
        subsampled |= len(q) < len(te)
        # exact copies are reported above; only look at the rest here
        q = q[~np.isin(row_ids[q], row_ids[tr])]
        if len(q) == 0:
            continue
        nn = NearestNeighbors(n_neighbors=1).fit(Z[tr])
        d, _ = nn.kneighbors(Z[q])
        hit = d[:, 0] <= thr
        n_q += len(q)
        if hit.any():
            n_near += int(hit.sum())
            near_folds.append(k)
    if n_near:
        frac = n_near / max(n_q, 1)
        sev = "high" if frac >= 0.05 else "medium" if frac >= 0.01 else "low"
        findings.append(
            Finding(
                check="near_duplicates",
                severity=sev,
                message=(
                    f"{frac:.1%} of (non-identical) test samples have a training sample within "
                    f"{near_rtol:g} x the typical inter-sample distance"
                ),
                evidence={"n_near": n_near, "n_queried": n_q, "fraction": frac,
                          "threshold": thr, "typical_distance": scale,
                          "folds_affected": near_folds, "subsampled": subsampled},
                fix=(
                    "find the source of the copies (augmentation before splitting, repeated "
                    "measurements, overlapping windows) and group them so they stay on one side"
                ),
            )
        )
    return findings


def _row_hash_ids(X: np.ndarray) -> np.ndarray:
    Xc = np.ascontiguousarray(X)
    Xc = np.where(Xc == 0, 0.0, Xc)  # -0.0 == 0.0
    v = Xc.view(np.dtype((np.void, Xc.dtype.itemsize * Xc.shape[1]))).ravel()
    _, ids = np.unique(v, return_inverse=True)
    return ids.ravel()


def _robust_scale(X: np.ndarray) -> np.ndarray:
    med = np.median(X, axis=0)
    q75, q25 = np.percentile(X, [75, 25], axis=0)
    s = q75 - q25
    std = X.std(axis=0)
    s = np.where(s > 0, s, np.where(std > 0, std, 1.0))
    return (X - med) / s


# ---------------------------------------------------------------------------
# 4. preprocessing fitted outside the folds
# ---------------------------------------------------------------------------
_IGNORE_ATTRS = {"n_features_in_", "n_samples_seen_", "feature_names_in_", "n_iter_", "n_components_"}


def check_preprocessing(
    X: np.ndarray,
    folds: Sequence[Fold],
    y: Optional[np.ndarray] = None,
    pipeline: Any = None,
    max_folds: int = 5,
    rtol: float = 1e-7,
) -> List[Finding]:
    """Detect preprocessing whose statistics were computed on the whole dataset.

    Two independent probes:

    * If ``pipeline`` contains **already fitted** transformers (scalers, PCA, feature
      selectors, ...), each one is re-fitted on the full data and on every training fold.
      If its learned statistics match the full-data fit and none of the fold fits, it was
      fitted before splitting.
    * Heuristic on ``X`` itself: columns that are *exactly* standardised (mean 0, std 1) or
      min-max scaled over the full dataset suggest it was normalised before the split.
    """
    findings: List[Finding] = []
    findings.extend(_globally_scaled(X))
    if pipeline is None:
        return findings
    steps = _transformer_steps(pipeline)
    Xin = X
    for name, est in steps:
        if not _is_fitted(est):
            break  # unfitted -> it will be fitted inside CV (correct)
        verdict = _attribute_fit(est, Xin, y, folds[:max_folds], rtol)
        if verdict is not None:
            supervised = _is_supervised(est)
            kind = type(est).__name__
            findings.append(
                Finding(
                    check="preprocessing_fit_on_full_data",
                    severity="critical" if supervised else "medium",
                    message=(
                        f"step '{name}' ({kind}) was fitted on the full dataset, not on the "
                        "training fold" + (" - it used the labels, so test labels leaked into "
                                           "feature construction" if supervised else "")
                    ),
                    evidence=verdict,
                    fix=(
                        "put the step inside a sklearn Pipeline and pass the *unfitted* pipeline "
                        "to cross_val_score, so it is re-fitted on each training fold"
                    ),
                )
            )
        try:
            Xin = est.transform(Xin)
        except Exception:  # noqa: BLE001 - downstream steps just are not checked
            break
        Xin = np.asarray(Xin)
    return findings


def _globally_scaled(X: np.ndarray) -> List[Finding]:
    n, d = X.shape
    if n < 20 or d == 0:
        return []
    mu = X.mean(0)
    sd = X.std(0)
    mn, mx = X.min(0), X.max(0)
    nonconst = sd > 0
    if nonconst.sum() == 0:
        return []
    z = (np.abs(mu) < 1e-6) & (np.abs(sd - 1) < 1e-6) & nonconst
    mm = (np.abs(mn) < 1e-12) & (np.abs(mx - 1) < 1e-12) & nonconst
    out = []
    for mask, what in ((z, "standardised (mean 0, std 1)"), (mm, "min-max scaled to [0, 1]")):
        frac = float(mask.sum() / nonconst.sum())
        if frac >= 0.9 and mask.sum() >= 2:
            out.append(
                Finding(
                    check="global_scaling",
                    severity="low",
                    message=(
                        f"{frac:.0%} of columns are exactly {what} over the whole dataset - "
                        "X was probably normalised before splitting"
                    ),
                    evidence={"fraction_columns": frac, "n_columns": int(nonconst.sum())},
                    fix=(
                        "pass raw features and normalise inside a Pipeline. Per-column scaling of "
                        "i.i.d. data usually inflates little, but per-subject/session "
                        "normalisation and anything supervised can inflate a lot"
                    ),
                )
            )
    return out


def _transformer_steps(pipeline: Any):
    from sklearn.pipeline import Pipeline

    if isinstance(pipeline, Pipeline):
        steps = list(pipeline.steps)
        if steps and hasattr(steps[-1][1], "predict") and not hasattr(steps[-1][1], "transform"):
            steps = steps[:-1]
        elif steps and hasattr(steps[-1][1], "predict"):
            steps = steps[:-1]
        return [(n, e) for n, e in steps if e not in (None, "passthrough")]
    if hasattr(pipeline, "transform"):
        return [(type(pipeline).__name__, pipeline)]
    return []


def _is_fitted(est: Any) -> bool:
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    try:
        check_is_fitted(est)
        return True
    except (NotFittedError, TypeError):
        return False


def _is_supervised(est: Any) -> bool:
    if hasattr(est, "get_support") or hasattr(est, "score_func"):
        return True  # feature selectors use y (SelectKBest, SelectFromModel, RFE, ...)
    try:
        from sklearn.utils import get_tags

        return bool(get_tags(est).target_tags.required)
    except Exception:  # noqa: BLE001 - older sklearn
        return False


def _fitted_attrs(est: Any) -> Dict[str, np.ndarray]:
    out = {}
    for k, v in vars(est).items():
        if not k.endswith("_") or k.startswith("_") or k in _IGNORE_ATTRS:
            continue
        if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
            out[k] = np.asarray([v], dtype=float)
        elif isinstance(v, np.ndarray) and v.dtype.kind in "biuf" and v.size:
            out[k] = v.astype(float)
    if hasattr(est, "get_support"):
        try:
            out["support"] = np.asarray(est.get_support(), dtype=float)
        except Exception:  # noqa: BLE001
            pass
    return out


def _attr_distance(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> float:
    keys = set(a) & set(b)
    if not keys:
        return math.inf
    worst = 0.0
    for k in keys:
        x, z = a[k], b[k]
        if x.shape != z.shape:
            return math.inf
        if k == "components_":  # PCA sign ambiguity
            s = np.sign(np.sum(x * z, axis=-1, keepdims=True))
            s[s == 0] = 1
            z = z * s
        num = np.linalg.norm(np.nan_to_num(x - z))
        den = np.linalg.norm(np.nan_to_num(x)) + np.linalg.norm(np.nan_to_num(z)) + 1e-300
        worst = max(worst, float(num / den))
    return worst


def _attribute_fit(est, X, y, folds, rtol):
    from sklearn.base import clone

    target = _fitted_attrs(est)
    if not target:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            full = clone(est).fit(X, y)
        except Exception:  # noqa: BLE001
            return None
        d_full = _attr_distance(target, _fitted_attrs(full))
        d_folds = []
        for tr, _ in folds:
            try:
                f = clone(est).fit(X[tr], None if y is None else y[tr])
            except Exception:  # noqa: BLE001
                continue
            d_folds.append(_attr_distance(target, _fitted_attrs(f)))
    if not d_folds:
        return None
    best_fold = float(min(d_folds))
    if d_full <= rtol and best_fold > max(10 * d_full, rtol * 10):
        return {"distance_to_full_fit": float(d_full), "min_distance_to_fold_fit": best_fold,
                "n_folds_compared": len(d_folds)}
    return None


# ---------------------------------------------------------------------------
# 5. label leakage probe
# ---------------------------------------------------------------------------
def check_label_probe(
    X: np.ndarray,
    y: np.ndarray,
    folds: Sequence[Fold],
    threshold: float = 0.98,
    max_features: int = 300,
    max_samples: int = 20000,
    random_state: int = 0,
) -> List[Finding]:
    """Flag single features that predict the target almost perfectly out-of-fold.

    For classification a shallow tree per feature is cross-validated with the user's folds;
    balanced accuracy >= ``threshold`` is reported. For regression ``|Spearman rho|`` over the
    whole data >= ``threshold`` is reported. Such features are often IDs, timestamps or
    quantities computed from the target.
    """
    rng = np.random.default_rng(random_state)
    n, d = X.shape
    feats = np.arange(d)
    sampled_features = False
    if d > max_features:
        feats = np.sort(rng.choice(d, max_features, replace=False))
        sampled_features = True
    hits = []
    if _is_classification(y):
        from sklearn.metrics import balanced_accuracy_score
        from sklearn.tree import DecisionTreeClassifier

        classes = np.unique(y)
        if len(classes) < 2:
            return []
        depth = max(1, int(math.ceil(math.log2(len(classes)))))
        use_folds = list(folds[:5])
        if n > max_samples:
            keep = np.zeros(n, dtype=bool)
            keep[rng.choice(n, max_samples, replace=False)] = True
            use_folds = [(tr[keep[tr]], te[keep[te]]) for tr, te in use_folds]
        for j in feats:
            col = X[:, j].reshape(-1, 1)
            scores = []
            for tr, te in use_folds:
                if len(tr) < 2 or len(te) < 1 or len(np.unique(y[tr])) < 2:
                    continue
                clf = DecisionTreeClassifier(max_depth=depth + 1, max_leaf_nodes=2 * len(classes),
                                             min_samples_leaf=5, random_state=0)
                clf.fit(col[tr], y[tr])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    scores.append(balanced_accuracy_score(y[te], clf.predict(col[te])))
            if scores and float(np.mean(scores)) >= threshold:
                hits.append((int(j), float(np.mean(scores))))
        metric = "out-of-fold balanced accuracy"
    else:
        from scipy.stats import spearmanr

        yf = np.asarray(y, dtype=float)
        for j in feats:
            col = X[:, j]
            if np.std(col) == 0:
                continue
            rho = spearmanr(col, yf).statistic
            if np.isfinite(rho) and abs(rho) >= threshold:
                hits.append((int(j), float(abs(rho))))
        metric = "|Spearman rho| with the target"
    if not hits:
        return []
    hits.sort(key=lambda t: -t[1])
    return [
        Finding(
            check="label_probe",
            severity="high",
            message=(
                f"{len(hits)} single feature(s) predict the target almost perfectly "
                f"({metric} >= {threshold:g}); best: column {hits[0][0]} = {hits[0][1]:.3f}"
            ),
            evidence={"columns": [h[0] for h in hits[:20]], "scores": [h[1] for h in hits[:20]],
                      "features_sampled": sampled_features},
            fix=(
                "check how these columns were produced - IDs, timestamps, post-outcome "
                "measurements and target encodings fitted on all rows are classic culprits"
            ),
        )
    ]


def _is_classification(y: Optional[np.ndarray]) -> bool:
    if y is None:
        return False
    y = np.asarray(y)
    if y.dtype.kind in "biuUSOb":
        return True
    if y.dtype.kind == "f":
        u = np.unique(y[np.isfinite(y)])
        return len(u) <= 20 and np.all(np.mod(u, 1) == 0)
    return False
