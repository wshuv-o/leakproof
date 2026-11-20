"""Non-EEG example: repeated recordings per patient (UCI Parkinsons voice dataset).

195 sustained-phonation recordings from 31 people (23 with Parkinson's disease), about six
recordings per person; 22 acoustic features; target = PD status. The diagnosis is a property
of the *person*, so a record-level random split lets the model recognise voices it has
already seen. Many papers report record-level accuracy on this dataset.

Source: Little et al. (2008), UCI ML repository, CC BY 4.0. ~40 KB download.

Usage: python examples/parkinsons_repeated_patients.py [--data-dir DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

import leakproof
from leakproof import SubjectKFold, estimate_inflation

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
ROOT = Path(__file__).resolve().parents[1]


def load(data_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)
    p = data_dir / "parkinsons.data"
    if not p.exists():
        urllib.request.urlretrieve(URL, p)
    with open(p, newline="") as fh:
        rows = list(csv.DictReader(fh))
    names = [r["name"] for r in rows]
    patient = np.array(["_".join(n.split("_")[:3]) for n in names])  # phon_R01_S01_1 -> phon_R01_S01
    y = np.array([int(r["status"]) for r in rows])
    feats = [k for k in rows[0] if k not in ("name", "status")]
    X = np.array([[float(r[k]) for k in feats] for r in rows])
    return X, y, patient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("LEAKPROOF_DATA", str(ROOT / "data")) + "/parkinsons")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    X, y, patient = load(Path(args.data_dir))
    print(f"{len(y)} recordings, {len(np.unique(patient))} patients, {X.shape[1]} features")

    leaky = StratifiedKFold(5, shuffle=True, random_state=0)
    rep = leakproof.audit(X, y, groups=patient, splitter=leaky)
    print("\n" + str(rep) + "\n")

    model = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=2)
    res = {}
    for metric in ("accuracy", "balanced_accuracy"):
        r = estimate_inflation(model, X, y, groups=patient, leaky_cv=leaky,
                               safe_cv=SubjectKFold(5, shuffle=True, random_state=0),
                               scoring=metric, n_boot=args.n_boot)
        print(r)
        res[metric] = r.to_dict()
    clean = leakproof.audit(X, y, groups=patient, splitter=SubjectKFold(5, shuffle=True, random_state=0))
    print("\nwith SubjectKFold:", clean.summary())
    out = {"dataset": "UCI Parkinsons (Little et al. 2008)", "n_recordings": int(len(y)),
           "n_patients": int(len(np.unique(patient))), "model": "RandomForest(300)",
           "results": res, "audit_findings": [f.to_dict() for f in rep]}
    (ROOT / "docs" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "results" / "parkinsons.json").write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
