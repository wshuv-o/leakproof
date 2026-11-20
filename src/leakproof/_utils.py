"""Small internal helpers: input validation and fold materialisation."""

from __future__ import annotations

import inspect
import warnings
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Fold = Tuple[np.ndarray, np.ndarray]


def as_2d(X: Any) -> np.ndarray:
    """Return a 2-D float array view of ``X`` (DataFrames, lists and 3-D arrays accepted).

    3-D inputs such as EEG epochs ``(n_trials, n_channels, n_times)`` are flattened per sample.
    """
    if hasattr(X, "to_numpy"):
        X = X.to_numpy()
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    elif X.ndim > 2:
        X = X.reshape(X.shape[0], -1)
    if X.dtype.kind not in "biuf":
        try:
            X = X.astype(float)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "leakproof needs numeric features; encode categorical columns first"
            ) from exc
    return X


def as_1d(a: Any, n: int, name: str) -> Optional[np.ndarray]:
    if a is None:
        return None
    if hasattr(a, "to_numpy"):
        a = a.to_numpy()
    a = np.asarray(a)
    if a.shape[0] != n:
        raise ValueError(f"{name} has {a.shape[0]} entries but X has {n} samples")
    return a


def as_times(times: Any, n: int) -> Optional[np.ndarray]:
    """Normalise ``times`` to an ``(n, 2)`` float array of ``[start, end)`` intervals.

    A 1-D input is treated as instantaneous samples (start == end).
    Datetime64 inputs are converted to seconds.
    """
    if times is None:
        return None
    if hasattr(times, "to_numpy"):
        times = times.to_numpy()
    t = np.asarray(times)
    if t.dtype.kind == "M":
        t = (t - t.min()).astype("timedelta64[ns]").astype(np.int64) / 1e9
    elif t.dtype.kind == "m":
        t = t.astype("timedelta64[ns]").astype(np.int64) / 1e9
    t = t.astype(float)
    if t.ndim == 1:
        t = np.stack([t, t], axis=1)
    if t.ndim != 2 or t.shape[1] != 2 or t.shape[0] != n:
        raise ValueError(
            f"times must have shape (n_samples,) or (n_samples, 2); got {t.shape} for n={n}"
        )
    if np.any(t[:, 1] < t[:, 0]):
        raise ValueError("times: every interval end must be >= its start")
    return t


def _accepts(fn: Any, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return False


def materialize_folds(
    splitter: Any,
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    groups: Optional[np.ndarray] = None,
    times: Optional[np.ndarray] = None,
) -> List[Fold]:
    """Turn a splitter / int / iterable of ``(train, test)`` into a list of index arrays."""
    from sklearn.model_selection import KFold

    n = X.shape[0]
    if splitter is None or isinstance(splitter, (int, np.integer)):
        k = 5 if splitter is None else int(splitter)
        splitter = KFold(n_splits=k, shuffle=True, random_state=0)
    with warnings.catch_warnings():
        # sklearn >= 1.6 warns when groups are passed to a splitter that ignores them
        warnings.filterwarnings("ignore", message=".*groups parameter is ignored.*")
        return _collect(splitter, X, y, groups, times, n)


def _collect(splitter, X, y, groups, times, n) -> List[Fold]:
    if hasattr(splitter, "split"):
        kwargs = {}
        if groups is not None and _accepts(splitter.split, "groups"):
            kwargs["groups"] = groups
        if times is not None and _accepts(splitter.split, "times"):
            kwargs["times"] = times
        it: Iterable = splitter.split(X, y, **kwargs)
    else:
        it = splitter
    folds: List[Fold] = []
    for tr, te in it:
        folds.append((_to_index(tr, n), _to_index(te, n)))
    if not folds:
        raise ValueError("splitter produced no folds")
    return folds


def _to_index(a: Sequence, n: int) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype == bool:
        if a.shape[0] != n:
            raise ValueError("boolean fold mask has wrong length")
        return np.flatnonzero(a)
    return a.astype(np.int64)


def splitter_name(splitter: Any) -> str:
    if splitter is None:
        return "KFold(n_splits=5, shuffle=True) [default]"
    if isinstance(splitter, (int, np.integer)):
        return f"KFold(n_splits={int(splitter)}, shuffle=True)"
    if hasattr(splitter, "split"):
        return repr(splitter)
    return "explicit folds"
