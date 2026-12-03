# leakproof

**Website: [leakproof-eval.vercel.app](https://leakproof-eval.vercel.app)**

**Is your ML result real?** leakproof finds evaluation leakage (9 kinds of signal from 5 detectors)
and measures how much it inflated your score. On real EEG (BNCI2014-001, 9 subjects, 28,512
windows), a window-level random K-fold reported **62.9%** 4-class accuracy for a random forest.
Leave-one-subject-out gives **28.4%**, so the inflation is **+34.6 points** (95% CI 32.8 to 36.5).
For shrinkage LDA the inflation is +9.6 points.

[![CI](https://github.com/wshuv-o/leakproof/actions/workflows/ci.yml/badge.svg)](https://github.com/wshuv-o/leakproof/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.9%E2%80%933.14-blue)
![deps](https://img.shields.io/badge/deps-numpy%20%7C%20scipy%20%7C%20scikit--learn-informational)

![Same EEG windows, same model, only the split changes](docs/img/eeg_inflation.png)

*Same 28,512 EEG windows, same features, same model. Only the cross-validation split changes.
Produced by [`examples/eeg_bnci2014_001.py`](examples/eeg_bnci2014_001.py) on the public BNCI2014-001 data.*

---

**The problem:** in EEG, medical and time-series work, the same subject, recording, overlapping
window or duplicated row often ends up on both sides of the train/test split, or a scaler or
feature selector is fitted before splitting. The reported score then measures memory, not
generalisation, and nothing in a standard `cross_val_score` call warns you.

## Install

```bash
pip install leakproof-eval              # import name: leakproof   CLI: leakproof
# not on PyPI yet? install from GitHub:
pip install "git+https://github.com/wshuv-o/leakproof"
```

Core dependencies are numpy, scipy and scikit-learn only. Python 3.9 to 3.14.

## Five lines

```python
import leakproof
from sklearn.model_selection import KFold

report = leakproof.audit(X, y, groups=subject_id, times=window_start_end,
                         splitter=KFold(5, shuffle=True))
print(report)
```

```
leakproof: LEAKAGE DETECTED (2 critical, 1 low)
  audited: n_samples=28512, n_features=88, n_folds=5, splitter=KFold(n_splits=5, random_state=0, shuffle=True)
  checks run: group_overlap, temporal, duplicates, preprocessing, label_probe

[CRITICAL] group_overlap: 9 of 9 groups appear in both train and test (100% of test samples have their group in the training fold)
    evidence: folds_affected=[0, 1, 2, 3, 4], n_overlapping_groups=9, n_groups=9, mean_test_fraction_leaked=1, ...
    fix: split by group: leakproof.SubjectKFold / LeaveOneSubjectOut, or sklearn GroupKFold with groups=<id per sample>

[CRITICAL] temporal_overlap: 100.0% of test windows overlap in time with a training window (shared raw samples on both sides of the split)
    evidence: n_test_overlapping=28504, n_test=28512, fraction=0.9997, folds_affected=[0, 1, 2, 3, 4]
    fix: split by trial/recording (SessionKFold) or use leakproof.PurgedKFold(purge=<window length>) so no window straddles the split
...
```

(This is the real audit of the EEG demo, saved in [`docs/results/eeg_bnci2014_001_audit.txt`](docs/results/eeg_bnci2014_001_audit.txt).)

Then measure what the leak cost you:

```python
from leakproof import estimate_inflation, LeaveOneSubjectOut
res = estimate_inflation(pipeline, X, y, groups=subject_id,
                         leaky_cv=KFold(5, shuffle=True, random_state=0),
                         safe_cv=LeaveOneSubjectOut())
print(res)
# accuracy: leaky 40.9 vs safe 31.3 -> inflation 9.6 pp [95% CI 7.4 to 11.6 pp; group bootstrap, n=2000]
```

The two schemes give pooled out-of-fold predictions for every sample. The CI comes from a
**paired cluster bootstrap over subjects**, because windows from one subject are not independent.

## What it detects

| detector | finding | needs | catches |
|---|---|---|---|
| group overlap | `group_overlap` | `groups=` | the same subject / patient / session in train and test |
| | `group_label_confound` | `groups=`, `y` | the label is constant per subject, so recognising the subject is enough to score |
| temporal | `temporal_overlap` | `times=` | test windows sharing raw samples with training windows (sliding windows, epochs) |
| | `temporal_adjacency` | `times=` | test samples right next to training samples: autocorrelation leak, no purge gap |
| duplicates | `exact_duplicates` | - | byte-identical rows across the split (row hashing) |
| | `near_duplicates` | - | rows within 1e-3 x the typical distance (robust scaling + nearest neighbour) |
| preprocessing | `preprocessing_fit_on_full_data` | fitted `pipeline=` | a scaler, PCA or **feature selector** whose fitted statistics match the full data and not the training fold (it re-fits a clone on each and compares) |
| | `global_scaling` | - | X that is exactly z-scored / min-max scaled over the whole dataset |
| label probe | `label_probe` | `y` | a single column that predicts the target almost perfectly out-of-fold (IDs, target-derived columns) |

Every finding carries a severity (`info` < `low` < `medium` < `high` < `critical`), machine-readable
`evidence`, and a `fix`. `report.to_json()` gives the whole report as JSON for CI artifacts.

## Leakage-safe splitters (scikit-learn compatible)

```python
from leakproof import SubjectKFold, LeaveOneSubjectOut, SessionKFold, LeaveOneSessionOut, PurgedKFold, make_groups

cross_val_score(model, X, y, groups=subject, cv=SubjectKFold(5, shuffle=True, random_state=0))
cross_val_score(model, X, y, groups=make_groups(subject, session), cv=LeaveOneSessionOut())
PurgedKFold(5, purge=1.0, embargo=0.5, times=window_start_end)  # blocked time folds with a gap
```

Group splitters refuse to run without `groups=` instead of silently falling back to a random split.

## CLI and CI

```bash
leakproof audit data.npz --groups subject                      # audits a shuffled 5-fold by default
leakproof audit data.npz --groups subject --folds fold         # your real split: test-fold id per sample
leakproof audit data.csv --y label --groups patient --times start,end --json
```

Exit code `0` = clean, `1` = leakage at or above `--fail-on` (default `medium`), `2` = usage error.

```python
# in your test suite
from leakproof import assert_no_leakage
def test_evaluation_protocol_is_clean():
    assert_no_leakage(X, y, groups=subject, splitter=my_cv)    # raises LeakageError with the report

# or with the bundled pytest plugin (auto-registered)
def test_eval(leakage_guard):
    leakage_guard(X, y, groups=subject, splitter=my_cv)
```

## Results on real data

All numbers below are produced by scripts in this repository. Re-run them to check.

### EEG motor imagery: BNCI2014-001 (BCI Competition IV 2a)

9 subjects x 288 training-session trials, 4 classes (chance = 25%). Each trial is cut into eleven
1-s windows with a 0.25-s step during imagery (75% overlap). Features: log-variance of 22
channels in 4 bands = 88 features. The data are about 380 MB, read with scipy (no MNE needed).

| model | random window 5-fold (leaky) | trial-wise 5-fold (subjects shared) | leave-one-subject-out | inflation, random vs LOSO (95% CI) |
|---|---|---|---|---|
| shrinkage LDA | 40.9% | 37.4% | 31.3% | **+9.6 pp** (7.4 to 11.6) |
| random forest (150 trees) | 62.9% | 35.3% | 28.4% | **+34.6 pp** (32.8 to 36.5) |

Where the inflation comes from:

| model | overlapping windows (random vs trial-wise) | shared subjects (trial-wise vs LOSO) |
|---|---|---|
| shrinkage LDA | +3.5 pp (2.8 to 4.2) | +6.1 pp (4.4 to 7.5) |
| random forest | +27.6 pp (25.0 to 30.4) | +7.0 pp (4.6 to 9.5) |

The random forest memorises the near-identical overlapping windows, so the random split makes it
look like the best model (62.9%). Under leave-one-subject-out it is the worst (28.4%, against 25% chance).
The model ranking flips. Full numbers, including per-subject LOSO accuracy:
[`docs/results/eeg_bnci2014_001.json`](docs/results/eeg_bnci2014_001.json).

```bash
python examples/eeg_bnci2014_001.py --data-dir /path/to/cache    # downloads ~380 MB once
```

### Not EEG: repeated recordings per patient (UCI Parkinsons voice data)

195 voice recordings from 32 recording-ID prefixes (the UCI page says 31 people), 6 to 7 recordings
each. The diagnosis is per person. With a random forest, a record-level stratified 5-fold scores
**92.3%** accuracy, while patient-wise 5-fold scores **77.9%**: **+14.4 pp** (95% CI 5.6 to 24.9).
Balanced accuracy goes from 86.5% to 63.6%: **+22.9 pp** (95% CI 8.3 to 37.8).
leakproof flags `group_overlap` (critical) and `group_label_confound` (high).
Script: [`examples/parkinsons_repeated_patients.py`](examples/parkinsons_repeated_patients.py).

### Synthetic classic: feature selection before CV

On 100 samples of pure noise with 2000 features and random labels, `SelectKBest(k=20)` fitted on all rows and
then cross-validated scores **81.0%**. Done inside the CV it scores **52.0%**. leakproof reports the
fitted selector as `preprocessing_fit_on_full_data` (critical).
Script: [`examples/feature_selection_leak.py`](examples/feature_selection_leak.py).

## False positives, honestly

`benchmarks/false_positive_rate.py` draws 100 random datasets per scenario. It plants the leak in one
copy and uses a correct split on an independent clean copy:

| planted leak | detected (>= medium) | clean split: any finding >= medium | clean split: any finding >= low |
|---|---|---|---|
| subject overlap | 100% | 0% | 0% |
| overlapping windows | 100% | 0% | 0% |
| exact duplicates (5%) | 100% | 0% | 1% |
| near duplicates (5%) | 100% | 0% | 1% |
| selector fit on all rows | 100% | 0% | 0% |
| target-derived column | 100% | 0% | 0% |

The two 1% entries are single `low` `near_duplicates` notes on clean low-dimensional Gaussian data,
where real nearest neighbours fall under the fixed threshold by chance. Read the 100% detection
rates with care: the planted leaks are blatant, for example 5% copied rows, a full random K-fold, or
a column equal to y plus noise. Subtle leaks, such as a 0.5% duplicate rate or a selector that only
partly saw the test rows, are not in this benchmark.

- On clean splits, the medium-or-above column is the rate that would fail CI at the default `--fail-on medium`.
- `low` findings are notes. The usual one is `temporal_adjacency` at block boundaries when there is no purge gap.
- The test suite (`tests/test_false_positives.py`) asserts zero medium-or-above findings on 30
  further clean random datasets (grouped, i.i.d. and windowed).
- Where it can misfire on real data:
  - Data with naturally repeated rows (coarse integer or categorical features) will show
    `exact_duplicates` across any random split. That is technically correct but may be harmless.
  - A dataset that ships pre-standardised triggers the `low` `global_scaling` note.
  - A genuinely trivial target trips `label_probe`.

## Use it from coding agents (Claude Code, Codex, Cursor)

The repo ships an [Agent Skill](https://agentskills.io/specification), [`skills/ml-leakage-audit/SKILL.md`](skills/ml-leakage-audit/SKILL.md).
It tells the agent to:

1. read your training and evaluation code for split, group and time mistakes;
2. run `leakproof audit` on your data;
3. report each finding with a fix and the measured inflation.

**Claude Code: install as a plugin.** This adds the skill plus a `/leakage-audit` command:

```text
/plugin marketplace add wshuv-o/leakproof
/plugin install leakproof@leakproof-tools
/leakage-audit train.py
```

You can also copy just the skill: `cp -r skills/ml-leakage-audit ~/.claude/skills/` (or into `.claude/skills/` of a project).

**Codex CLI.** Codex reads skills from `.agents/skills/` in the repo, or `~/.agents/skills/` for your user:

```bash
mkdir -p ~/.agents/skills && cp -r skills/ml-leakage-audit ~/.agents/skills/
```

**Cursor.** Cursor reads `.cursor/skills/` in a project, and also picks up `.claude/skills/` and `.codex/skills/`:

```bash
mkdir -p .cursor/skills && cp -r /path/to/leakproof/skills/ml-leakage-audit .cursor/skills/
```

The skill needs `pip install leakproof-eval` (or the GitHub install above) in the environment the agent uses.

## How it compares

| | what it does | how leakproof differs |
|---|---|---|
| scikit-learn `GroupKFold`, `LeaveOneGroupOut`, `TimeSeriesSplit` | correct splitters, if you choose them and pass `groups` | leakproof **audits** whatever split you used, explains what leaked, and measures the inflation. Its splitters refuse to run without groups. `PurgedKFold` adds purge and embargo, which sklearn lacks. |
| [deepchecks](https://github.com/deepchecks/deepchecks) train-test validation | data-integrity checks on one train/test pair (sample mix / duplicates, date and index overlap, feature-label correlation change) | leakproof works across all CV folds and understands subjects, recordings and window intervals. It inspects fitted preprocessing for full-data fitting and estimates the score inflation with a CI. It is much smaller than deepchecks: no dashboards, no drift or model checks. |
| [MOABB](https://github.com/NeuroTechX/moabb) evaluations | standard within-session, cross-session and cross-subject protocols for its EEG datasets | MOABB prevents leakage when you use its pipeline. leakproof checks arbitrary code and data (EEG or not) and tells you how wrong a non-MOABB protocol was. They complement each other. |
| [leakproof-ml](https://pypi.org/project/leakproof-ml/) (PyPI, v0.0.2) | a framework that **prevents** leakage by construction. It requires an explicit splitter and a Pipeline, and offers nested-CV tuning with optuna and test-fold-only feature importance (+ `ShuffledGroupKFold`). | leakproof **detects** leakage in an evaluation you already ran, without rewriting it. It adds temporal-window overlap, duplicate and fitted-preprocessing checks, and the inflation estimate. It does not do tuning or interpretability: use leakproof-ml (or a sklearn Pipeline + nested CV) for that. |

## Limits

- leakproof sees the arrays, folds and fitted objects you give it. It cannot see leakage inside
  code it never touches. Examples: features computed with future data upstream, or hyperparameters
  tuned on the reported test fold.
- Temporal checks need `times=`, and group checks need `groups=`. Without them those detectors are
  skipped, and the report says so.
- The preprocessing check works for fitted scikit-learn-style transformers with numeric fitted
  attributes (`mean_`, `scale_`, `components_`, `get_support()`, ...). Stochastic transformers
  without a fixed `random_state` cannot be matched.
- Near-duplicate detection uses a fixed relative threshold. It misses transformed copies (rescaled,
  re-referenced) and can be noisy in 1-3 dimensional data.
- The label probe tests one feature at a time, so leakage spread over many features is not caught.
- The inflation CI resamples groups. With few subjects (like the 9 here) it is wide and approximate.
- The EEG demo is a deliberately simple log-variance + LDA/RF baseline, not a state-of-the-art decoder.
  The point is the gap between protocols, not the absolute accuracy.

## Cite

See [`CITATION.cff`](CITATION.cff). If leakproof caught something in your work, an issue telling
us what it was helps make the detectors better.

MIT licensed. Contributions welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and
[good first issues](docs/good-first-issues.md).
