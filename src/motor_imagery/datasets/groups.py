"""Intra-session splits that keep windows from each trial together."""

import warnings
from numbers import Integral

import numpy as np
from sklearn.model_selection import StratifiedKFold


def intra_session_splits(keys, labels, *, seed=42, max_folds=5):
    """Return pairs of train/test window indices for one session and condition.

    Supply one Trial.key and binary label per window. Hold out each run if
    every run contains both classes. Otherwise stratify unique trials, using
    at most max_folds folds and never weighting by the number of windows.
    """
    if not isinstance(max_folds, Integral) or max_folds < 2:
        raise ValueError("max_folds must be an integer >= 2")
    y = np.asarray(labels)
    if not len(keys) or y.shape != (len(keys),) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected one binary label (0 or 1) per window")

    trials = {}
    runs = {}
    for key, label in zip(keys, y, strict=True):
        if not isinstance(key, tuple) or len(key) != 6 or not all(
            isinstance(v, Integral) or (isinstance(v, str) and v.strip()) for v in key
        ):
            raise ValueError("Expected complete Trial.key tuples")
        if key[:4] != keys[0][:4]:
            raise ValueError("Expected one dataset, subject, condition and session")
        if trials.setdefault(key, label) != label:
            raise ValueError("Conflicting labels for windows of the same trial")
        runs.setdefault(key[4], set()).add(label)

    targets = np.asarray(list(trials.values()), dtype=int)
    n_folds = min(max_folds, np.bincount(targets, minlength=2).min())
    if n_folds < 2:
        raise ValueError("Need at least two distinct trials per class")

    if len(runs) > 1 and all(len(classes) == 2 for classes in runs.values()):
        fold_by_run = {run: i for i, run in enumerate(runs)}
        window_folds = np.array([fold_by_run[key[4]] for key in keys])
        n_folds = len(runs)
    else:
        if len(runs) > 1:
            warnings.warn("Single-class run: splitting by trial instead of run", stacklevel=2)
        splitter = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
        trial_keys = list(trials)
        fold_by_trial = {}
        for fold, (_, test) in enumerate(splitter.split(trial_keys, targets)):
            for i in test:
                fold_by_trial[trial_keys[i]] = fold
        window_folds = np.array([fold_by_trial[key] for key in keys])

    return [
        (np.flatnonzero(window_folds != fold), np.flatnonzero(window_folds == fold))
        for fold in range(n_folds)
    ]
