"""The one-call entry point: :func:`audit`."""

from __future__ import annotations

from typing import Any, Iterable, Optional, Union

import numpy as np

from . import checks as _c
from ._report import Report
from ._utils import as_1d, as_2d, as_times, materialize_folds, splitter_name

ALL_CHECKS = ("group_overlap", "temporal", "duplicates", "preprocessing", "label_probe")


def audit(
    X: Any,
    y: Any = None,
    *,
    groups: Any = None,
    times: Any = None,
    splitter: Any = None,
    pipeline: Any = None,
    recordings: Any = None,
    checks: Union[str, Iterable[str]] = "all",
    near_dup_rtol: float = 1e-3,
    label_probe_threshold: float = 0.98,
    random_state: int = 0,
) -> Report:
    """Audit a train/test splitting scheme for evaluation leakage.

    Parameters
    ----------
    X : array-like, shape (n_samples, ...)
        Features. 3-D arrays (e.g. EEG epochs) are flattened per sample.
    y : array-like, optional
        Targets. Enables the label-leakage probe and the group/label confound check.
    groups : array-like, optional
        Subject / patient / session id per sample. Enables the group-overlap check.
    times : array-like, optional
        Per-sample timestamp ``(n,)`` or window interval ``(n, 2)`` = ``[start, end]``.
        Enables the temporal overlap / adjacency check.
    splitter : CV splitter, int, or iterable of (train, test), optional
        What you actually evaluate with. ``None`` audits a shuffled 5-fold ``KFold``
        (the most common default). Group-aware splitters receive ``groups``.
    pipeline : estimator, optional
        If it contains already *fitted* preprocessing steps, they are checked for having been
        fitted on the whole dataset.
    recordings : array-like, optional
        Recording id per sample; times are compared only within a recording. Defaults to
        ``groups`` when given (windows of different subjects never share raw samples).
    checks : "all" or list of names
        Any of ``group_overlap``, ``temporal``, ``duplicates``, ``preprocessing``,
        ``label_probe``.

    Returns
    -------
    Report
        Iterable of :class:`Finding`, with ``.ok``, ``.has_leakage()``, ``.to_json()``.

    Examples
    --------
    >>> import numpy as np, leakproof
    >>> X = np.random.default_rng(0).normal(size=(60, 4)); y = np.repeat([0, 1], 30)
    >>> subj = np.repeat(np.arange(6), 10)
    >>> rep = leakproof.audit(X, y, groups=subj)          # default shuffled KFold
    >>> rep.has_leakage()
    True
    >>> leakproof.audit(X, y, groups=subj, splitter=leakproof.SubjectKFold(3)).ok
    True
    """
    Xa = as_2d(X)
    n = Xa.shape[0]
    ya = as_1d(y, n, "y")
    ga = as_1d(groups, n, "groups")
    ta = as_times(times, n)
    ra = as_1d(recordings, n, "recordings")
    if ra is None:
        ra = ga

    wanted = ALL_CHECKS if checks == "all" else tuple(checks)
    unknown = set(wanted) - set(ALL_CHECKS)
    if unknown:
        raise ValueError(f"unknown checks {sorted(unknown)}; choose from {ALL_CHECKS}")

    folds = materialize_folds(splitter, Xa, ya, ga, ta)
    rep = Report(
        meta={
            "n_samples": n,
            "n_features": int(Xa.shape[1]),
            "n_folds": len(folds),
            "splitter": splitter_name(splitter),
        }
    )

    def run(name, fn):
        rep.checks_run.append(name)
        rep.findings.extend(fn())

    if "group_overlap" in wanted:
        if ga is None:
            rep.checks_skipped["group_overlap"] = "no groups= given (subject/patient/session ids)"
        else:
            run("group_overlap", lambda: _c.check_group_overlap(ga, folds, ya))
    if "temporal" in wanted:
        if ta is None:
            rep.checks_skipped["temporal"] = "no times= given"
        else:
            run("temporal", lambda: _c.check_temporal(ta, folds, ra))
    if "duplicates" in wanted:
        run("duplicates", lambda: _c.check_duplicates(Xa, folds, near_rtol=near_dup_rtol,
                                                     random_state=random_state))
    if "preprocessing" in wanted:
        run("preprocessing", lambda: _c.check_preprocessing(Xa, folds, ya, pipeline))
    if "label_probe" in wanted:
        if ya is None:
            rep.checks_skipped["label_probe"] = "no y given"
        else:
            run("label_probe", lambda: _c.check_label_probe(
                Xa, ya, folds, threshold=label_probe_threshold, random_state=random_state))
    return rep
