"""Headline demo: how much does window-level random K-fold inflate EEG motor-imagery accuracy?

Dataset: BNCI 2014-001 (BCI Competition IV 2a), 9 subjects, 4-class motor imagery
(left hand, right hand, feet, tongue), 22 EEG channels at 250 Hz. We use the 288 training-
session ("T") trials of every subject. Files are fetched straight from the BNCI Horizon
server (~42 MB per subject, ~380 MB total) and read with scipy - no MNE/MOABB needed.

Pipeline (a standard, deliberately simple BCI baseline):
  band-pass in 4 bands (8-12, 12-16, 16-24, 24-30 Hz) -> 1 s sliding windows every 0.25 s
  during the imagery period (2.5-6 s after trial start, 11 windows per trial) ->
  log-variance per channel and band (88 features) -> StandardScaler -> shrinkage LDA.

Three evaluation protocols on the *same* windows and pipeline:
  1. random window-level 5-fold   (windows of one trial, and subjects, on both sides)
  2. trial-wise 5-fold            (no window straddles the split; subjects still shared)
  3. leave-one-subject-out        (the honest cross-subject number)

Usage:
  python examples/eeg_bnci2014_001.py --data-dir D:/data/bnci2014_001 [--subjects 1 2 3]
Writes docs/img/eeg_inflation.png, docs/results/eeg_bnci2014_001.json and the audit text.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import leakproof
from leakproof import LeaveOneSubjectOut, SubjectKFold, estimate_inflation, make_groups

URL = "http://bnci-horizon-2020.eu/database/data-sets/001-2014/A{:02d}T.mat"
BANDS = [(8, 12), (12, 16), (16, 24), (24, 30)]
FS = 250
WIN = 1.0       # seconds
STEP = 0.25     # seconds
T_START, T_END = 2.5, 6.0  # imagery period, seconds from trial onset (cue at 2 s)
CLASSES = ["left hand", "right hand", "feet", "tongue"]
ROOT = Path(__file__).resolve().parents[1]


def fetch(subject: int, data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    p = data_dir / f"A{subject:02d}T.mat"
    if not p.exists() or p.stat().st_size < 1_000_000:
        print(f"  downloading {p.name} ...", flush=True)
        urllib.request.urlretrieve(URL.format(subject), p)
    return p


def subject_windows(path: Path, subject: int):
    """Return per-window features, labels, trial ids, run ids and [start, end] times (s)."""
    mat = loadmat(path, struct_as_record=False, squeeze_me=True)
    runs = mat["data"]
    sos = [butter(4, b, btype="bandpass", fs=FS, output="sos") for b in BANDS]
    win, step = int(WIN * FS), int(STEP * FS)
    offsets = np.arange(int(T_START * FS), int(T_END * FS) - win + 1, step)
    feats, ys, trials, run_ids, times = [], [], [], [], []
    trial_counter = 0
    for r, run in enumerate(np.atleast_1d(runs)):
        trial_starts = np.atleast_1d(run.trial)
        if trial_starts.size == 0 or np.atleast_1d(run.y).size == 0:
            continue  # the first runs of each session are EOG calibration, no trials
        eeg = np.asarray(run.X, dtype=float)[:, :22]  # last 3 channels are EOG
        eeg = np.nan_to_num(eeg)
        filtered = [sosfiltfilt(s, eeg, axis=0) for s in sos]
        for t0, lab in zip(trial_starts.astype(int) - 1, np.atleast_1d(run.y).astype(int)):
            for off in offsets:
                a = t0 + off
                seg = [np.log(np.var(f[a:a + win], axis=0) + 1e-12) for f in filtered]
                feats.append(np.concatenate(seg))
                ys.append(lab - 1)
                trials.append(trial_counter)
                run_ids.append(r)
                times.append((a / FS, (a + win) / FS))
            trial_counter += 1
    n = len(ys)
    return (np.asarray(feats), np.asarray(ys), np.asarray(trials), np.asarray(run_ids),
            np.asarray(times), np.full(n, subject))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("LEAKPROOF_DATA", str(ROOT / "data")) + "/bnci2014_001")
    ap.add_argument("--subjects", type=int, nargs="*", default=list(range(1, 10)))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--models", nargs="*", default=None, help="subset: lda forest")
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--plot-only", action="store_true", help="redraw the chart from the saved JSON")
    args = ap.parse_args()
    if args.plot_only:
        res = json.loads((ROOT / "docs" / "results" / "eeg_bnci2014_001.json").read_text())
        plot(res, ROOT / "docs" / "img" / "eeg_inflation.png")
        return
    data_dir = Path(args.data_dir)

    t_load = time.time()
    parts = []
    for s in args.subjects:
        print(f"subject {s}: features", flush=True)
        parts.append(subject_windows(fetch(s, data_dir), s))
    X, y, trial, run, times, subj = (np.concatenate(z) for z in zip(*parts))
    trial_key = make_groups(subj, trial)  # globally unique trial id
    rec_key = make_groups(subj, run)      # one recording = one run of one subject
    print(f"{X.shape[0]} windows x {X.shape[1]} features from {len(np.unique(trial_key))} trials, "
          f"{len(args.subjects)} subjects ({time.time() - t_load:.0f}s)")

    random_cv = KFold(5, shuffle=True, random_state=0)
    trial_cv = SubjectKFold(5, shuffle=True, random_state=0)  # grouped by *trial* here
    loso_folds = list(LeaveOneSubjectOut().split(X, y, subj))

    # ---- audit the leaky protocol -------------------------------------------------
    rep = leakproof.audit(X, y, groups=subj, times=times, recordings=rec_key, splitter=random_cv)
    print("\n" + str(rep) + "\n")

    models = {
        "shrinkage LDA": make_pipeline(StandardScaler(),
                                       LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        "random forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                                n_jobs=args.n_jobs, random_state=0),
    }
    if args.models:
        models = {k: v for k, v in models.items() if k.split()[-1].lower() in args.models
                  or k.split()[0].lower() in args.models}
    results = {}
    for name, pipe in models.items():
        t0 = time.time()
        cross = estimate_inflation(pipe, X, y, groups=subj, leaky_cv=random_cv, safe_cv=loso_folds,
                                   n_boot=args.n_boot)
        win = estimate_inflation(pipe, X, y, groups=trial_key, leaky_cv=random_cv, safe_cv=trial_cv,
                                 bootstrap_groups=subj, n_boot=args.n_boot)
        subj_only = estimate_inflation(pipe, X, y, groups=trial_key, leaky_cv=trial_cv,
                                       safe_cv=loso_folds, bootstrap_groups=subj, n_boot=args.n_boot)
        print(f"[{name}] random window K-fold vs leave-one-subject-out:", cross)
        print(f"[{name}] random window K-fold vs trial-wise K-fold:   ", win)
        print(f"[{name}] trial-wise K-fold vs leave-one-subject-out:  ", subj_only)
        print(f"[{name}] ({time.time() - t0:.0f}s)", flush=True)
        results[name] = {
            "accuracy": {
                "random_window_kfold": cross.leaky_score,
                "trial_wise_kfold": win.safe_score,
                "leave_one_subject_out": cross.safe_score,
            },
            "inflation_pp": {
                "random_vs_loso": [100 * cross.inflation, 100 * cross.ci_low, 100 * cross.ci_high],
                "random_vs_trialwise": [100 * win.inflation, 100 * win.ci_low, 100 * win.ci_high],
                "trialwise_vs_loso": [100 * subj_only.inflation, 100 * subj_only.ci_low,
                                      100 * subj_only.ci_high],
            },
            "loso_accuracy_per_subject": {int(s): float(v) for s, v in
                                          zip(np.unique(subj), cross.safe_fold_scores)},
        }

    out = {
        "dataset": "BNCI2014_001 (BCI Competition IV 2a), training sessions",
        "subjects": args.subjects,
        "n_windows": int(X.shape[0]),
        "n_trials": int(len(np.unique(trial_key))),
        "n_features": int(X.shape[1]),
        "chance": 0.25,
        "features": "4-band log-variance per channel (88 feats), 1 s windows every 0.25 s",
        "ci": f"95% percentile, paired cluster bootstrap over subjects, n_boot={args.n_boot}",
        "models": results,
        "audit_findings": [f.to_dict() for f in rep],
    }
    (ROOT / "docs" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "results" / "eeg_bnci2014_001.json").write_text(json.dumps(out, indent=2, default=str))
    (ROOT / "docs" / "results" / "eeg_bnci2014_001_audit.txt").write_text(str(rep) + "\n")
    if not args.no_plot:
        plot(out, ROOT / "docs" / "img" / "eeg_inflation.png")


def plot(res, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    leak_c, safe_c = "#eb6834", "#2a78d6"
    labels = ["Random window-level 5-fold", "Trial-wise 5-fold (subjects shared)",
              "Leave-one-subject-out"]
    keys = ["random_window_kfold", "trial_wise_kfold", "leave_one_subject_out"]
    colors = [leak_c, leak_c, safe_c]
    models = list(res["models"])
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.9), dpi=160,
                             sharey=True, squeeze=False)
    fig.patch.set_facecolor(surface)
    ypos = np.arange(3)[::-1]
    for ax, name in zip(axes[0], models):
        m = res["models"][name]
        vals = [100 * m["accuracy"][k] for k in keys]
        ax.set_facecolor(surface)
        ax.barh(ypos, vals, color=colors, height=0.58, edgecolor=surface, linewidth=2)
        for yp, v in zip(ypos, vals):
            ax.text(v + 1.2, yp, f"{v:.1f}%", va="center", ha="left", color=ink, fontsize=10.5,
                    fontweight="bold")
        ax.axvline(25, color=ink2, lw=1, ls=(0, (3, 3)))
        ax.text(25.8, 2.42, "chance", color=ink2, fontsize=8, va="center")
        infl, lo, hi = m["inflation_pp"]["random_vs_loso"]
        ax.set_title(f"{name}: +{infl:.1f} pp inflation\n(95% CI {lo:.1f} to {hi:.1f})",
                     color=ink, fontsize=10.5, loc="left", fontweight="bold")
        ax.set_xlim(0, 80)
        ax.set_xlabel("4-class accuracy (%)", color=ink2, fontsize=9)
        ax.tick_params(colors=ink2, length=0)
        ax.xaxis.grid(True, color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0][0].set_yticks(ypos)
    axes[0][0].set_yticklabels(labels, color=ink, fontsize=9.5)
    axes[0][-1].legend(handles=[Patch(color=leak_c, label="leaky protocol"),
                                Patch(color=safe_c, label="leakage-safe protocol")],
                       loc="lower right", frameon=False, fontsize=8.5, labelcolor=ink2)
    fig.suptitle("Same EEG windows, same model: only the split changes",
                 color=ink, fontsize=12.5, fontweight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.01,
             f"BNCI2014-001 (BCI Competition IV 2a): {len(res['subjects'])} subjects, "
             f"{res['n_windows']} one-second windows (75% overlap) from {res['n_trials']} trials, "
             "88 log-variance features.\nInflation = random window K-fold minus "
             "leave-one-subject-out; 95% CI from a paired subject-cluster bootstrap. "
             "Script: examples/eeg_bnci2014_001.py",
             color=ink2, fontsize=6.6)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=surface)
    print("wrote", path)


if __name__ == "__main__":
    main()
