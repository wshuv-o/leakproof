import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


def make_subject_data(rng, n_subjects=12, per_subject=40, n_features=8, subject_shift=2.0,
                      label_per_subject=False):
    """Data with a strong per-subject offset (the subject fingerprint that leaks across splits)."""
    groups = np.repeat(np.arange(n_subjects), per_subject)
    offsets = rng.normal(scale=subject_shift, size=(n_subjects, n_features))
    if label_per_subject:
        y = np.repeat(np.arange(n_subjects) % 2, per_subject)
    else:
        y = np.tile(np.repeat([0, 1], per_subject // 2), n_subjects)
    X = offsets[groups] + rng.normal(size=(len(groups), n_features)) + 0.3 * y[:, None]
    return X, y, groups


def make_windows(rng, n_rec=4, n_win=200, win=1.0, step=0.5, n_features=6):
    """Sliding windows over several recordings, each recording on its own clock."""
    starts = np.tile(np.arange(n_win) * step, n_rec)
    rec = np.repeat(np.arange(n_rec), n_win)
    times = np.stack([starts, starts + win], axis=1)
    X = rng.normal(size=(len(starts), n_features))
    y = (np.sin(starts / 10.0) > 0).astype(int)
    return X, y, times, rec
