---
description: Audit this project's ML evaluation for data leakage (subject overlap, overlapping windows, preprocessing before the split, duplicates) and estimate the score inflation
argument-hint: "[path to training script or data file]"
---

Audit the machine-learning evaluation in this project for evaluation leakage, following the
`ml-leakage-audit` skill from this plugin.

Target: $ARGUMENTS (if empty, find the main training / evaluation script yourself).

1. Read the code that loads, preprocesses, splits and scores the data. List every place where a
   split, a fit on the full data, or a group/subject/session/time column is involved, with file
   and line numbers.
2. If the data is available locally and Python works, install `leakproof-eval` if it is missing,
   export the arrays the code really uses to an `.npz`, and run `leakproof audit` with
   `--groups` / `--times` / `--folds` as appropriate. If a leak is found and the model is cheap
   to run, measure it with `leakproof.estimate_inflation`.
3. Report: a one-line verdict, the measured inflation (or "not measured" and why), a table of
   findings (severity, leak, evidence, fix), and the smallest code change that removes each leak.

Do not modify the user's files unless they ask; show the fix as a diff.
