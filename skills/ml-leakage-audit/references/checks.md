# leakproof checks: what each one measures

| check (finding name) | needs | fires when | severity |
|---|---|---|---|
| `group_overlap` | `groups=` | any group id appears in the train and test side of a fold | critical |
| `group_label_confound` | `groups=`, class `y` | the label is constant within >= 95% of groups (identity predicts label) | high if groups overlap, else info |
| `temporal_overlap` | `times=` | a test window shares time (open-interval overlap or identical start) with a training window of the same recording | critical if >= 5% of test, else high |
| `temporal_adjacency` | `times=` | a test sample has a non-overlapping training sample within one window length (or one sampling step) | high >= 50%, medium >= 5%, else low |
| `exact_duplicates` | - | a test row is byte-identical to a training row | high >= 1%, else medium |
| `near_duplicates` | - | a test row is within 1e-3 x the median pairwise distance of a training row (robust-scaled) | high >= 5%, medium >= 1%, else low |
| `preprocessing_fit_on_full_data` | fitted `pipeline=` | the fitted step's statistics equal a full-data refit and differ from every training-fold refit | critical if the step uses y (selectors), else medium |
| `global_scaling` | - | >= 90% of columns are exactly z-scored or min-max scaled over the whole dataset | low |
| `label_probe` | `y` | a single feature reaches >= 0.98 out-of-fold balanced accuracy (classification) or abs Spearman >= 0.98 (regression) | high |

Times are compared only within one recording (`recordings=`, defaulting to `groups=`).
Without `recordings`, all samples are assumed to share one clock.

False positives (from `benchmarks/false_positive_rate.py`, 100 random clean datasets per
scenario, 6 scenarios): no finding at medium or above on any clean split. 2 of 600 clean
datasets got a `low` `near_duplicates` note (low-dimensional Gaussian data). Detection of the
planted (blatant) leaks was 100% in every scenario. The `low` `temporal_adjacency` note appears at
block boundaries of blocked splits without a purge gap, which is real but usually small.

Not detected: leakage through hyperparameter tuning on the test fold, leakage that happened in
code you did not hand over (features already computed with future data), label noise, and
distribution shift. The duplicate check misses copies that were transformed (e.g. rescaled).
