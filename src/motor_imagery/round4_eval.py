"""Fixed training subsets for held-out participants and chronological transfer."""

from collections import defaultdict
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .baselines import make_models

BASELINES = ("OAS-TS-LR", "PSD-LR")


def design(labels, cap, seed):
    """Keys are (person, day, condition). All indices refer to eligible trials."""
    donors = defaultdict(list)
    targets = defaultdict(list)
    jobs = []
    for key, y in sorted(labels.items()):
        person, day, task = key
        if task != "Trn1":
            continue
        donors[person].extend((key, i, c) for i, c in enumerate(y))
        if len(set(y)) == 2:
            targets[person].append(key)
        if min(np.bincount(y, minlength=2)) < 2:
            continue
        for experiment, test in (("Trn_to_Bar", (person, day, "BarTrn1")),
                                 ("Previous_to_Trn", (person, day+1, "Trn1"))):
            if test in labels and len(set(labels[test])) == 2:
                jobs.append((experiment, [(key, list(range(len(y))))], [test]))
    selected = defaultdict(list)
    for person, entries in donors.items():
        pools = [[(key, i) for key, i, label in entries if label == c] for c in (0, 1)]
        count = min(cap, *map(len, pools))
        if count < 2:
            continue
        by_day = defaultdict(list)
        rng = np.random.default_rng([seed, person])
        for pool in pools:
            for j in rng.choice(len(pool), size=count, replace=False):
                key, i = pool[j]
                by_day[key].append(i)
        selected[person] = sorted(by_day.items())
    for person, tests in targets.items():
        train = [part for other, parts in selected.items() if other != person for part in parts]
        if train:
            jobs.append(("LOSO", train, tests))
    return jobs


def evaluate(model, jobs, labels, features, seed):
    records, errors = [], []
    for fold, (experiment, train, tests) in enumerate(jobs):
        assert not {key for key, _ in train}.intersection(tests)
        if experiment == "LOSO":
            assert not {k[0] for k, _ in train}.intersection(k[0] for k in tests)
        estimator = (make_models(200, seed)[model] if model in BASELINES else
                     make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)))
        start = perf_counter()
        try:
            x = np.concatenate([features(key)[idx] for key, idx in train])
            y = np.concatenate([labels[key][idx] for key, idx in train])
            estimator.fit(x, y)
            del x
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            errors.append(dict(fold=fold, stage="fit", error=str(exc)))
            continue
        fit_s = perf_counter()-start
        for key in tests:
            start = perf_counter()
            try:
                pred = estimator.predict(features(key))
                score = float(balanced_accuracy_score(labels[key], pred))
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                errors.append(dict(fold=fold, stage="predict", test=key, error=str(exc)))
                continue
            records.append(dict(person=key[0], day=key[1], experiment=experiment, fold=fold,
                                score=score, prediction=pred.tolist(), fit_s=fit_s,
                                predict_s=perf_counter()-start))
    return dict(records=records, errors=errors)
