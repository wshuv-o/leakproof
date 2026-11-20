"""Measure how often each detector fires on clean splits (false positives) and on planted leaks
(detection rate), over many random synthetic datasets.

python benchmarks/false_positive_rate.py [--trials 100]
Writes docs/results/false_positive_rate.json and prints a Markdown table.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import KFold

from leakproof import PurgedKFold, SubjectKFold, audit

ROOT = Path(__file__).resolve().parents[1]


def scen_grouped(rng, leak):
    n_sub, per, d = rng.integers(6, 25), rng.integers(10, 60), rng.integers(2, 60)
    g = np.repeat(np.arange(n_sub), per)
    X = rng.normal(size=(len(g), d)) + rng.normal(size=(n_sub, d))[g]
    y = rng.integers(0, 2, len(g))
    cv = KFold(5, shuffle=True, random_state=0) if leak else SubjectKFold(5, shuffle=True, random_state=0)
    return dict(X=X, y=y, groups=g, splitter=cv), "group_overlap"


def scen_windows(rng, leak):
    n = int(rng.integers(500, 3000))
    step = 0.25
    starts = np.arange(n) * step
    t = np.stack([starts, starts + 1.0], 1)
    X = rng.normal(size=(n, int(rng.integers(3, 40))))
    y = rng.integers(0, 2, n)
    cv = KFold(5, shuffle=True, random_state=0) if leak else PurgedKFold(5, purge=1.0, times=t)
    return dict(X=X, y=y, times=t, splitter=cv), "temporal_overlap"


def scen_duplicates(rng, leak):
    n, d = int(rng.integers(200, 3000)), int(rng.integers(2, 80))
    X = rng.normal(size=(n, d))
    if leak:
        k = max(1, int(0.05 * n))
        X = np.vstack([X, X[rng.choice(n, k, replace=False)]])
    y = rng.integers(0, 2, len(X))
    return dict(X=X, y=y, splitter=KFold(5, shuffle=True, random_state=0)), "exact_duplicates"


def scen_near_duplicates(rng, leak):
    n, d = int(rng.integers(200, 3000)), int(rng.integers(2, 80))
    X = rng.normal(size=(n, d))
    if leak:
        k = max(1, int(0.05 * n))
        idx = rng.choice(n, k, replace=False)
        X = np.vstack([X, X[idx] + rng.normal(scale=1e-5, size=(k, d))])
    y = rng.integers(0, 2, len(X))
    return dict(X=X, y=y, splitter=KFold(5, shuffle=True, random_state=0)), "near_duplicates"


def scen_selector(rng, leak):
    n, d = int(rng.integers(80, 400)), int(rng.integers(50, 500))
    X = rng.normal(size=(n, d))
    y = rng.integers(0, 2, n)
    folds = list(KFold(5, shuffle=True, random_state=0).split(X))
    sel = SelectKBest(f_classif, k=10)
    sel.fit(X, y) if leak else sel.fit(X[folds[0][0]], y[folds[0][0]])
    return dict(X=X, y=y, splitter=folds, pipeline=sel), "preprocessing_fit_on_full_data"


def scen_label(rng, leak):
    n, d = int(rng.integers(200, 2000)), int(rng.integers(5, 100))
    X = rng.normal(size=(n, d))
    y = (X[:, 0] + X[:, 1] + rng.normal(size=n) > 0).astype(int)
    if leak:
        X[:, int(rng.integers(2, d))] = y + rng.normal(scale=0.05, size=n)
    return dict(X=X, y=y, splitter=KFold(5, shuffle=True, random_state=0)), "label_probe"


SCENARIOS = {
    "subject overlap": scen_grouped,
    "overlapping windows": scen_windows,
    "exact duplicates (5%)": scen_duplicates,
    "near duplicates (5%)": scen_near_duplicates,
    "selector fit on all rows": scen_selector,
    "target-derived column": scen_label,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    args = ap.parse_args()
    rows = {}
    for name, fn in SCENARIOS.items():
        stats = {"detected": 0, "clean_any_medium": 0, "clean_any_low": 0, "clean_checks": Counter()}
        for i in range(args.trials):
            rng = np.random.default_rng(10_000 + i)
            kw, target = fn(rng, leak=True)
            rep = audit(**kw)
            stats["detected"] += bool(rep.filter("medium", check=target))
            rng = np.random.default_rng(20_000 + i)
            kw, _ = fn(rng, leak=False)
            rep = audit(**kw)
            stats["clean_any_medium"] += rep.has_leakage("medium")
            stats["clean_any_low"] += rep.has_leakage("low")
            for f in rep.filter("low"):
                stats["clean_checks"][f.check] += 1
        rows[name] = {
            "trials": args.trials,
            "detection_rate": stats["detected"] / args.trials,
            "false_positive_rate_medium_or_above": stats["clean_any_medium"] / args.trials,
            "false_positive_rate_low_or_above": stats["clean_any_low"] / args.trials,
            "clean_findings_by_check": dict(stats["clean_checks"]),
        }
        print(name, rows[name], flush=True)
    (ROOT / "docs" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "results" / "false_positive_rate.json").write_text(json.dumps(rows, indent=2))
    print("\n| planted leak | detected (>= medium) | clean split: any finding >= medium | clean split: any finding >= low |")
    print("|---|---|---|---|")
    for k, r in rows.items():
        print(f"| {k} | {r['detection_rate']:.0%} | {r['false_positive_rate_medium_or_above']:.0%} | "
              f"{r['false_positive_rate_low_or_above']:.0%} |")


if __name__ == "__main__":
    main()
