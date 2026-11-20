"""Command line interface: ``leakproof audit data.npz --groups subject``.

Exit codes: 0 = no findings at/above ``--fail-on``, 1 = leakage found, 2 = usage error.
"""

from __future__ import annotations

import argparse
import csv
import sys
from typing import Dict, List, Optional

import numpy as np

from . import __version__
from .audit import ALL_CHECKS, audit

SPLITTERS = ("kfold", "stratified", "subject", "loso", "purged", "timeseries")


def _load_npz(path: str) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _load_csv(path: str) -> Dict[str, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        raise ValueError("empty CSV")
    header, body = rows[0], rows[1:]
    cols: Dict[str, np.ndarray] = {}
    for j, name in enumerate(header):
        raw = [r[j] if j < len(r) else "" for r in body]
        try:
            cols[name] = np.array([float(v) for v in raw])
        except ValueError:
            cols[name] = np.array(raw)
    return cols


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="leakproof", description="Catch evaluation leakage in ML experiments.")
    p.add_argument("--version", action="version", version=f"leakproof {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="audit a dataset + split scheme for leakage")
    a.add_argument("data", help=".npz (arrays) or .csv (columns) file")
    a.add_argument("--x", default="X", help="npz key holding features (default X). For CSV: all "
                   "numeric columns not used for anything else")
    a.add_argument("--y", default=None, help="key/column with the target (npz default: y if present)")
    a.add_argument("--groups", default=None, help="key/column with subject/patient/session ids")
    a.add_argument("--times", default=None,
                   help="key/column with timestamps; 'start,end' for two CSV columns or an (n,2) npz array")
    a.add_argument("--recordings", default=None, help="key/column with recording ids (times compared within)")
    a.add_argument("--folds", default=None,
                   help="key/column giving the test-fold id of each sample (your actual split); "
                        "overrides --splitter")
    a.add_argument("--splitter", default="kfold", choices=SPLITTERS,
                   help="split scheme to audit when --folds is not given (default: shuffled kfold)")
    a.add_argument("--n-splits", type=int, default=5)
    a.add_argument("--purge", type=float, default=0.0, help="purge for --splitter purged")
    a.add_argument("--checks", default="all", help=f"comma list from {','.join(ALL_CHECKS)}")
    a.add_argument("--fail-on", default="medium", choices=["info", "low", "medium", "high", "critical"])
    a.add_argument("--json", action="store_true", help="print the report as JSON")
    return p


def _splitter(name: str, k: int, purge: float, times):
    from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit

    from .splitters import LeaveOneSubjectOut, PurgedKFold, SubjectKFold

    return {
        "kfold": lambda: KFold(k, shuffle=True, random_state=0),
        "stratified": lambda: StratifiedKFold(k, shuffle=True, random_state=0),
        "subject": lambda: SubjectKFold(k),
        "loso": lambda: LeaveOneSubjectOut(),
        "purged": lambda: PurgedKFold(k, purge=purge, times=times),
        "timeseries": lambda: TimeSeriesSplit(k),
    }[name]()


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return _audit(args)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        print(f"leakproof: error: {exc}", file=sys.stderr)
        return 2


def _audit(args) -> int:
    path = args.data
    is_csv = path.lower().endswith(".csv")
    cols = _load_csv(path) if is_csv else _load_npz(path)

    def get(key):
        if key is None:
            return None
        if key not in cols:
            raise KeyError(f"'{key}' not found in {path}; available: {sorted(cols)}")
        return cols[key]

    y_key = args.y if args.y is not None else ("y" if "y" in cols and not is_csv else None)
    times = None
    used = {k for k in (y_key, args.groups, args.recordings, args.folds) if k}
    if args.times:
        if "," in args.times:
            a, b = args.times.split(",", 1)
            times = np.stack([get(a), get(b)], axis=1).astype(float)
            used |= {a, b}
        else:
            times = get(args.times)
            used.add(args.times)
    if is_csv:
        feats = [k for k, v in cols.items() if k not in used and v.dtype.kind in "biuf"]
        if not feats:
            raise ValueError("no numeric feature columns left in the CSV")
        X = np.stack([cols[k] for k in feats], axis=1)
    else:
        X = get(args.x)
    y = get(y_key)
    groups = get(args.groups)
    recordings = get(args.recordings)
    if args.folds:
        from sklearn.model_selection import PredefinedSplit

        splitter = PredefinedSplit(get(args.folds))
    else:
        splitter = _splitter(args.splitter, args.n_splits, args.purge, times)
    checks = "all" if args.checks == "all" else [c.strip() for c in args.checks.split(",") if c.strip()]
    rep = audit(X, y, groups=groups, times=times, recordings=recordings, splitter=splitter, checks=checks)
    print(rep.to_json() if args.json else rep)
    return 1 if rep.has_leakage(args.fail_on) else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
