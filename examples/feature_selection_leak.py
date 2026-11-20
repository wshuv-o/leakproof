"""Synthetic classic: feature selection before cross-validation on pure noise.

2000 noise features, 100 samples, random labels -> the true accuracy is 50%.
Selecting the 20 "best" features on the full data and then cross-validating gives a
confident-looking, entirely fake score. leakproof spots the selector fitted on all rows.
"""

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

import leakproof

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 2000))
y = rng.integers(0, 2, 100)
cv = StratifiedKFold(5, shuffle=True, random_state=0)

selector = SelectKBest(f_classif, k=20).fit(X, y)  # <- the mistake: fitted on all rows
leaky = cross_val_score(LogisticRegression(), selector.transform(X), y, cv=cv).mean()
honest = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression()),
                         X, y, cv=cv).mean()
print(f"select-then-CV accuracy: {leaky:.1%}   select-inside-CV accuracy: {honest:.1%}")

print(leakproof.audit(X, y, splitter=cv, pipeline=selector))
