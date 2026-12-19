"""MI-12 · Comparações pareadas por dia e participante na rodada 4."""

from pathlib import Path

import numpy as np
import pandas as pd

from .round3_stats import _interval

_KEYS = ["experiment", "window", "model"]
_METRICS = ["n", "n_days", "score", "ci_low", "ci_high"]
_SIZES = ("xtiny", "tiny", "small", "base")


def _aggregate(values):
    """Average days before people. Input index is (person, day)."""
    by_person = values.dropna().groupby(level="person").agg(["mean", "size"])
    scores = by_person["mean"].to_numpy()
    low, high = _interval(scores, seed=42)
    return by_person, dict(n=len(scores), n_days=int(by_person["size"].sum()),
                           score=scores.mean(), ci_low=low, ci_high=high)


def _random_means(table, seeds):
    """Require the same subjects and days for every seed in a mean or SD."""
    deviations = {}
    for size in _SIZES:
        columns = [f"{size}-random-{seed}" for seed in seeds]
        if not columns or not set(columns).issubset(table):
            continue
        common = table[columns].dropna()
        if common.empty:
            continue
        model = f"{size}-random-mean"
        table[model] = common.mean(axis=1)
        seed_scores = common.groupby(level="person").mean().mean(axis=0)
        deviations[model] = seed_scores.std(ddof=1)
    return deviations


def _contrasts(table, design):
    for size in _SIZES:
        model = f"{size}-pretrained"
        if model not in table:
            continue
        for comparator in (f"{size}-random-mean", "tiny-pretrained", "OAS-TS-LR"):
            if comparator == model or comparator not in table:
                continue
            # Alignment on person AND day, before averaging within a participant.
            delta = (table[model] - table[comparator]).dropna()
            if not delta.empty:
                _, metrics = _aggregate(delta)
                yield dict(**design, model=model, comparator=comparator, **metrics)


def summarize(rows, root: Path, seeds):
    """Report each model and initialization, complete seed sets and paired contrasts."""
    seeds = tuple(seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate random seed")
    frame = pd.DataFrame(rows, columns=[*_KEYS, "person", "day", "score"])
    if frame.isna().any().any() or not frame.score.between(0, 1).all():
        raise ValueError("Expected complete rows with balanced accuracy in [0, 1]")
    if frame.duplicated([*_KEYS, "person", "day"]).any():
        raise ValueError("Duplicate model score for the same person and day")
    people, group, paired = [], [], []
    tables = {}
    for (experiment, window), block in frame.groupby(["experiment", "window"]):
        design = dict(experiment=experiment, window=window)
        table = block.pivot(index=["person", "day"], columns="model", values="score")
        deviations = _random_means(table, seeds)
        tables[experiment, window] = table
        for model in table:
            individual, metrics = _aggregate(table[model])
            people.extend(dict(**design, model=model, person=person, n_days=n, score=score)
                          for person, score, n in individual.itertuples(name=None))
            group.append(dict(**design, model=model, **metrics, seed_sd=deviations.get(model, np.nan)))
        paired.extend(_contrasts(table, design))
    timing = []
    for (experiment, window), table in tables.items():
        for reference in ("cue", "start0"):
            if window in ("cue", reference) or (experiment, reference) not in tables:
                continue
            other = tables[experiment, reference]
            for model in table.columns.intersection(other.columns):
                delta = (table[model] - other[model]).dropna()
                if not delta.empty:
                    _, metrics = _aggregate(delta)
                    timing.append(dict(experiment=experiment, window=window, model=model,
                                       reference=reference, **metrics))
    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, records, fields in [
        ("participants", people, ["person", "n_days", "score"]),
        ("group", group, [*_METRICS, "seed_sd"]),
        ("timing", timing, ["reference", *_METRICS]),
        ("paired", paired, ["comparator", *_METRICS]),
    ]:
        pd.DataFrame(records, columns=[*_KEYS, *fields]).to_csv(root / f"{name}.csv", index=False)
