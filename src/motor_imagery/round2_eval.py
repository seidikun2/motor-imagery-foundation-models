"""Controles com novo ajuste por permutação nas mesmas partições."""

from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .baselines import _log_bandpower


def shuffled_targets(train, splits, intra, count, seed):
    blocks = defaultdict(list)
    for fold, (a, b) in enumerate(splits):
        for i in (b if intra else a):
            blocks[fold, train["keys"][i][4]].append(i)
    rng = np.random.default_rng(seed)
    labels = np.tile(train["y"], (count, 1))
    for indices in blocks.values():
        labels[:, indices] = rng.permuted(labels[:, indices], axis=1)
    return labels


def features(batch, name):
    if name == "PSD-LR":
        return _log_bandpower(batch["data"]["EEG"] * 1e6, 200)
    return batch["data"][name]


def permute(train, test, result, count, seed):
    """Shuffle within run and fold. Holdout labels stay fixed."""
    splits = [(np.array(a), np.array(b)) for a, b in result["splits"]]
    shuffled = shuffled_targets(train, splits, train is test, count, seed)
    truth = shuffled if train is test else np.tile(test["y"], (count, 1))
    rows = {}
    for name in ("PSD-LR", "Tiny-pretrained-L12-global", "Tiny-random-L12-global"):
        if name not in result["scores"]:
            continue
        x = features(train, name)
        z = x if train is test else features(test, name)
        predictions = np.empty_like(truth)
        for a, b in splits:
            scaler = StandardScaler().fit(x[a])
            src, dst = scaler.transform(x[a]), scaler.transform(z[b])
            for i, labels in enumerate(shuffled):
                estimator = LogisticRegression(max_iter=2000, random_state=seed)
                predictions[i, b] = estimator.fit(src, labels[a]).predict(dst)
        scores = sum(((truth == c) & (predictions == c)).sum(axis=1) /
                     (truth == c).sum(axis=1) for c in (0, 1)) / 2
        rows[name] = scores.tolist()
    return rows


def null_report(nulls):
    report = []
    for (experiment, protocol, model), people in sorted(nulls.items()):
        estimates = np.stack([np.mean(days, axis=0) for days in people.values()])
        observed, *draws = estimates.mean(axis=0).tolist()
        report.append(dict(experiment=experiment, protocol=protocol, model=model,
                           n_people=len(people), observed=observed, null_mean=float(np.mean(draws)),
                           null_p95=float(np.percentile(draws, 95)), repetitions=len(draws)))
    return report
