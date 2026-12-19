"""MI-12. Contrastes pareados e intervalos pontuais por participante."""

from pathlib import Path

import numpy as np
import pandas as pd

_DESIGN = ["experiment", "window", "size"]
_UNIT = [*_DESIGN, "person", "day", "repeat"]
_TINY = "Tiny-pretrained-L03-flat"
_CONTROLS = ["Tiny-random-L03-flat", "OAS-TS-LR"]


def _pairs(frame):
    # Exigir a mesma subamostra de treino antes de calcular qualquer média.
    tiny = frame[frame.model == _TINY]
    controls = frame[frame.model.isin(_CONTROLS)].rename(
        columns={"model": "comparator", "score": "control"}
    )
    pairs = tiny.merge(controls, on=_UNIT, validate="one_to_many")
    pairs["score"] -= pairs.pop("control")
    return pairs


def _interval(scores, seed):
    if len(scores) < 3:
        return np.nan, np.nan
    draws = np.random.default_rng(seed).choice(scores, size=(2000, len(scores)))
    return np.quantile(draws.mean(axis=1), [0.025, 0.975])


def _aggregate(frame, keys, seed):
    days = frame.groupby([*keys, "person", "day"], as_index=False).agg(
        n_repeats=("repeat", "size"), score=("score", "mean")
    )
    people = days.groupby([*keys, "person"], as_index=False).agg(
        n_days=("day", "size"), n_repeats=("n_repeats", "sum"), score=("score", "mean")
    )
    grouped = people.groupby(keys)
    stats = grouped.agg(
        n=("person", "size"), n_days=("n_days", "sum"),
        n_repeats=("n_repeats", "sum"), score=("score", "mean")
    )
    stats["ci_low"] = stats["ci_high"] = np.nan
    for key, group in grouped:
        stats.loc[key, ["ci_low", "ci_high"]] = _interval(group.score.to_numpy(), seed)
    return people, stats.reset_index()


def summarize(rows, root: Path, seed=42):
    """Cada dia pesa igualmente por pessoa e cada pessoa pesa igualmente no grupo."""
    frame = pd.DataFrame(rows, columns=[*_UNIT, "model", "score"])
    if frame.isna().any().any() or not frame.score.between(0, 1).all():
        raise ValueError("Expected complete rows with balanced accuracy in [0, 1]")
    if frame.duplicated([*_UNIT, "model"]).any():
        raise ValueError("Duplicate score for a model and training subset")
    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    keys = [*_DESIGN, "model"]
    people, group = _aggregate(frame, keys, seed)
    _, paired = _aggregate(_pairs(frame), [*keys, "comparator"], seed)
    people.to_csv(root / "participants.csv", index=False)
    group.to_csv(root / "group.csv", index=False)
    paired.to_csv(root / "paired.csv", index=False)
