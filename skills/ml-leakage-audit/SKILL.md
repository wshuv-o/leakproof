---
name: ml-leakage-audit
description: Audits machine-learning training and evaluation code and data for evaluation leakage - the same subject, patient or session in train and test, overlapping or adjacent time windows across the split, exact or near-duplicate rows, scalers/PCA/feature selection fitted before splitting, and target-derived features - then runs the leakproof CLI or Python API on the data and reports each finding with severity, evidence, a concrete fix and the measured score inflation. Use when the user asks whether an ML, EEG/BCI, medical, biosignal or time-series result is trustworthy, mentions data leakage, cross-validation, GroupKFold, subject-wise or leave-one-subject-out evaluation, or when reviewing code that calls train_test_split, KFold or cross_val_score.
license: MIT
compatibility: Needs Python 3.9+ and pip install "git+https://github.com/wshuv-o/leakproof" (numpy, scipy, scikit-learn). Works in Claude Code, Codex CLI, Cursor and other Agent Skills clients.
metadata:
  author: Wahiduzzaman Suva
  version: "0.1.0"
  homepage: https://github.com/wshuv-o/leakproof
---

# ML evaluation leakage audit

Goal: tell the user whether their reported score is real, which leaks inflate it, how to fix
each one, and how many points the leak is worth. Be concrete; quote file and line numbers.

## Step 1 - read the evaluation code

Find the code that loads data, preprocesses, splits and scores (search for
`train_test_split`, `KFold`, `StratifiedKFold`, `ShuffleSplit`, `cross_val_score`,
`cross_validate`, `GridSearchCV`, `fit_transform`, `StandardScaler`, `PCA`, `SelectKBest`,
`SMOTE`, `.sample(frac=`, `np.random.permutation`). Check, in this order:

1. **Unit of independence.** Is there a subject / patient / participant / session / recording /
   site / device id column? Does the split use it (`GroupKFold`, `LeaveOneGroupOut`,
   `groups=`)? A row-level random split on data with repeated measurements per subject is the
   most common and largest leak.
2. **Windows / epochs / segments.** Are samples cut from continuous signals with a sliding
   window? If windows overlap (step < window length) and the split is random over windows,
   test windows share raw samples with training windows.
3. **Time order.** For forecasting or any autocorrelated series, is the split random? Is there
   a gap (purge/embargo) between train and test? Are features computed with rolling windows
   that look into the future (`center=True`, `shift(-k)`, full-series normalisation)?
4. **Preprocessing before the split.** Any `fit` / `fit_transform` of a scaler, imputer, PCA,
   ICA, feature selector, target encoder, SMOTE/oversampling or augmentation on the full dataset
   *before* the CV loop? It must live inside a `Pipeline` passed unfitted to the CV function.
   Supervised steps (feature selection, target encoding, oversampling) are the dangerous ones.
5. **Duplicates.** Are rows duplicated (merges, augmentation before splitting, repeated
   exports)?
6. **Features derived from the target or from the future** (IDs, timestamps, post-outcome
   measurements, "length of stay" when predicting discharge, etc.).
7. **Model selection on the test set** (tuning or early stopping on the reported fold).

## Step 2 - run leakproof on the data

Install if needed: `pip install "git+https://github.com/wshuv-o/leakproof"` (import name `leakproof`, CLI `leakproof`).

Save the arrays the user's code actually uses, then audit the split they actually use:

```python
import numpy as np
np.savez("audit.npz", X=X, y=y, subject=subject_ids, fold=test_fold_id_per_sample)
```

```bash
leakproof audit audit.npz --groups subject --folds fold        # their real folds
leakproof audit audit.npz --groups subject --splitter kfold    # what a random 5-fold would do
leakproof audit data.csv --y label --groups patient_id --times start,end --json
```

Exit code 0 = clean, 1 = leakage at/above `--fail-on` (default `medium`), 2 = usage error.
Use the Python API when the user has a splitter object or a fitted pipeline:

```python
import leakproof
report = leakproof.audit(X, y, groups=subject, times=windows,  # windows: (n, 2) [start, end]
                         recordings=run_id, splitter=cv, pipeline=fitted_pipeline_or_None)
print(report)            # findings sorted by severity, each with evidence and fix
```

Pass `pipeline=` only when the user's preprocessing object is already fitted; leakproof then
re-fits it on the full data and on each training fold and reports which one it matches.

## Step 3 - measure the inflation

When a leak is found and you can run the user's model, quantify it on the same data:

```python
from leakproof import estimate_inflation, SubjectKFold
from sklearn.model_selection import KFold
res = estimate_inflation(model_or_pipeline, X, y, groups=subject,
                         leaky_cv=KFold(5, shuffle=True, random_state=0),
                         safe_cv=SubjectKFold(5), scoring="balanced_accuracy")
print(res)  # leaky vs safe score, inflation in points, 95% CI from a subject-cluster bootstrap
```

For windowed signals compare against a trial- or recording-grouped split too
(`groups=make_groups(subject, trial)`), so the user sees how much comes from overlapping windows
and how much from shared subjects. Keep runs small if the dataset is large (subsample subjects,
not windows).

## Step 4 - report

Use this structure:

```
Verdict: <score is / is not trustworthy as reported>
Measured inflation: <leaky> -> <safe> (<delta> points, 95% CI <lo> to <hi>)   # or "not measured"

| severity | leak | evidence | fix |
|---|---|---|---|
| critical | subject overlap | 9/9 subjects in train and test of every fold (train.py:42) | GroupKFold / leakproof.SubjectKFold with groups=subject |
```

Then give the corrected code (the smallest diff: wrap preprocessing in a `Pipeline`, switch the
splitter, add `groups=`, add a purge gap) and say which claim in their paper or README changes.

Rules:
- Report only what you saw in code or what leakproof measured; label anything else as a suspicion.
- Do not call a `low`/`info` finding a leak; mention it as a note.
- A score that drops to near chance under the safe split is a result, not a bug: say so plainly.
- If you could not run the audit (no data, no Python), say so and give the exact command to run.

See [references/checks.md](references/checks.md) for what each check measures and its
false-positive behaviour.
