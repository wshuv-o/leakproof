"""Leakage-safe cross-validation splitters (scikit-learn compatible).

All splitters follow the scikit-learn ``BaseCrossValidator`` protocol, so they can be passed
as ``cv=`` to ``cross_val_score``, ``GridSearchCV`` and friends.

* :class:`SubjectKFold` / :class:`LeaveOneSubjectOut` - every subject lands entirely in train
  or entirely in test.
* :class:`SessionKFold` / :class:`LeaveOneSessionOut` - the same guarantee for recording
  sessions (use :func:`make_groups` to build ``subject/session`` keys).
* :class:`PurgedKFold` - contiguous blocks in time with a *purge* (drop training samples whose
  interval comes within ``purge`` of the test block) and an *embargo* after each test block,
  in the spirit of de Prado's purged K-fold.
"""

from __future__ import annotations

from typing import Any, Iterator, Optional, Tuple

import numpy as np
from sklearn.model_selection import BaseCrossValidator

from ._utils import as_times

__all__ = [
    "SubjectKFold",
    "LeaveOneSubjectOut",
    "SessionKFold",
    "LeaveOneSessionOut",
    "PurgedKFold",
    "make_groups",
]


def make_groups(*keys: Any, sep: str = "/") -> np.ndarray:
    """Combine several per-sample keys into one group label.

    >>> make_groups(["s1", "s1", "s2"], [1, 2, 1])
    array(['s1/1', 's1/2', 's2/1'], dtype='<U4')
    """
    if not keys:
        raise ValueError("make_groups needs at least one key array")
    arrs = [np.asarray(k).astype(str) for k in keys]
    n = arrs[0].shape[0]
    if any(a.shape[0] != n for a in arrs):
        raise ValueError("all key arrays must have the same length")
    out = arrs[0]
    for a in arrs[1:]:
        out = np.char.add(np.char.add(out, sep), a)
    return out


class _GroupKFoldBase(BaseCrossValidator):
    """Greedy size-balanced group K-fold with optional shuffling of equal-size groups."""

    _what = "group"

    def __init__(self, n_splits: int = 5, shuffle: bool = False, random_state: Optional[int] = None):
        if int(n_splits) < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = int(n_splits)
        self.shuffle = shuffle
        self.random_state = random_state

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def _iter_test_indices(self, X: Any = None, y: Any = None, groups: Any = None):  # pragma: no cover
        raise NotImplementedError

    def split(self, X: Any, y: Any = None, groups: Any = None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        if groups is None:
            raise ValueError(
                f"{type(self).__name__} needs groups= (one {self._what} id per sample); "
                "without it a split cannot be leakage-safe"
            )
        groups = np.asarray(groups)
        n = len(groups)
        if X is not None and len(X) != n:
            raise ValueError("X and groups have different lengths")
        uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
        if len(uniq) < self.n_splits:
            raise ValueError(
                f"cannot make {self.n_splits} folds from {len(uniq)} distinct {self._what}s"
            )
        rng = np.random.default_rng(self.random_state)
        order = np.arange(len(uniq))
        if self.shuffle:
            order = rng.permutation(order)
        # stable sort by size (desc) keeps the shuffled order among equal-size groups
        order = order[np.argsort(-counts[order], kind="stable")]
        fold_of_group = np.empty(len(uniq), dtype=int)
        load = np.zeros(self.n_splits)
        for g in order:
            f = int(np.argmin(load))
            fold_of_group[g] = f
            load[f] += counts[g]
        fold = fold_of_group[inv]
        idx = np.arange(n)
        for f in range(self.n_splits):
            yield idx[fold != f], idx[fold == f]


class SubjectKFold(_GroupKFoldBase):
    """K-fold where each subject appears in exactly one test fold and never in its train fold.

    Parameters
    ----------
    n_splits : int, default 5
    shuffle : bool, default False
        Shuffle the assignment of equally sized subjects to folds.
    random_state : int, optional

    Pass subject ids as ``groups`` to ``split`` (or to ``cross_val_score(..., groups=)``).
    """

    _what = "subject"


class SessionKFold(_GroupKFoldBase):
    """K-fold over recording sessions: no session is ever split between train and test.

    For cross-session *and* cross-subject safety, pass subject ids; for within-subject
    cross-session evaluation pass ``make_groups(subject, session)``.
    """

    _what = "session"


class _LeaveOneGroupOutBase(BaseCrossValidator):
    _what = "group"

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        if groups is None:
            raise ValueError(f"{type(self).__name__} needs groups=")
        return len(np.unique(groups))

    def _iter_test_indices(self, X: Any = None, y: Any = None, groups: Any = None):  # pragma: no cover
        raise NotImplementedError

    def split(self, X: Any, y: Any = None, groups: Any = None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        if groups is None:
            raise ValueError(f"{type(self).__name__} needs groups= (one {self._what} id per sample)")
        groups = np.asarray(groups)
        uniq = np.unique(groups)
        if len(uniq) < 2:
            raise ValueError(f"need at least two distinct {self._what}s")
        idx = np.arange(len(groups))
        for g in uniq:
            m = groups == g
            yield idx[~m], idx[m]


class LeaveOneSubjectOut(_LeaveOneGroupOutBase):
    """Hold out one subject per fold (the standard cross-subject protocol)."""

    _what = "subject"

    def __repr__(self) -> str:
        return "LeaveOneSubjectOut()"


class LeaveOneSessionOut(_LeaveOneGroupOutBase):
    """Hold out one session per fold (the standard cross-session protocol)."""

    _what = "session"

    def __repr__(self) -> str:
        return "LeaveOneSessionOut()"


class PurgedKFold(BaseCrossValidator):
    """Blocked K-fold for time-ordered data with purging and an embargo.

    Samples are ordered by start time and cut into ``n_splits`` contiguous blocks. For each
    test block, training samples are dropped when their ``[start, end]`` interval lies within
    ``purge`` time units of the test block (this removes overlapping windows *and* adjacent,
    autocorrelated ones), and additionally within ``embargo`` units *after* the block.

    Parameters
    ----------
    n_splits : int, default 5
    purge : float, default 0.0
        Gap enforced on both sides of each test block, in the units of ``times``. Even with
        ``purge=0`` any training interval that *overlaps* the test block is removed.
    embargo : float, default 0.0
        Extra gap enforced after each test block (labels computed from future data).
    times : array-like, optional
        ``(n,)`` timestamps or ``(n, 2)`` ``[start, end]`` intervals. Can also be passed to
        :meth:`split`. If omitted everywhere the sample index is used as time.

    Notes
    -----
    Blocks are defined on a single global timeline. If you have several independent
    recordings, offset their clocks (e.g. ``t + recording_id * 1e6``) or split by recording
    with :class:`SessionKFold` instead.
    """

    def __init__(self, n_splits: int = 5, purge: float = 0.0, embargo: float = 0.0, times: Any = None):
        if int(n_splits) < 2:
            raise ValueError("n_splits must be >= 2")
        if purge < 0 or embargo < 0:
            raise ValueError("purge and embargo must be >= 0")
        self.n_splits = int(n_splits)
        self.purge = purge
        self.embargo = embargo
        self.times = times

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def _iter_test_indices(self, X: Any = None, y: Any = None, groups: Any = None):  # pragma: no cover
        raise NotImplementedError

    def split(self, X: Any, y: Any = None, groups: Any = None, times: Any = None):
        n = len(X)
        t = times if times is not None else self.times
        if t is None:
            t = np.arange(n, dtype=float)
        t = as_times(t, n)
        if n < self.n_splits:
            raise ValueError("more folds than samples")
        order = np.argsort(t[:, 0], kind="stable")
        blocks = np.array_split(order, self.n_splits)
        start, end = t[:, 0], t[:, 1]
        for test in blocks:
            t0 = start[test].min()
            t1 = end[test].max()
            lo = t0 - self.purge
            hi = t1 + self.purge + self.embargo
            # train interval [s, e] must lie strictly outside [lo, hi]
            keep = (end < lo) | (start > hi)
            keep[test] = False
            yield np.flatnonzero(keep), np.sort(test)

    def __repr__(self) -> str:
        return f"PurgedKFold(n_splits={self.n_splits}, purge={self.purge}, embargo={self.embargo})"
