"""Resumos de acurácia balanceada e contrastes pareados da segunda rodada."""

from pathlib import Path

import numpy as np
import pandas as pd

_DESIGN = ["experiment", "protocol", "window", "band", "reference"]
_VISIT = [*_DESIGN, "person", "day", "phase"]
_COLUMNS = [*_VISIT, "model", "score"]


def _pairs(frame):
    """Pareia dias antes de tirar a média de cada pessoa."""
    tiny = frame[frame.model.str.startswith("Tiny-pretrained-")].copy()
    random = tiny.model.str.replace("Tiny-pretrained-", "Tiny-random-", n=1, regex=False)
    comparisons = pd.concat([tiny.assign(comparator=random), tiny.assign(comparator="OAS-TS-LR")])
    controls = frame.rename(columns={"model": "comparator", "score": "control"})
    matched = comparisons.merge(controls, on=[*_VISIT, "comparator"], validate="many_to_one")
    matched["score"] -= matched.pop("control")
    return matched


def _aggregate(frame, keys, seed):
    """Atribui um voto por pessoa, inclusive na média global entre fases."""
    overall = frame.assign(phase="global")
    people = pd.concat([frame, overall]).groupby([*keys, "person"], as_index=False).agg(
        n_days=("day", "size"), score=("score", "mean")
    )
    groups = people.groupby(keys, as_index=False).agg(
        n=("person", "size"), n_days=("n_days", "sum"), score=("score", "mean")
    )
    groups["ci_low"] = groups["ci_high"] = np.nan
    # Mesmas reamostragens para grupos com o mesmo n. A ordem é por pessoa.
    values = people.score.to_numpy()
    starts = (groups.n.cumsum() - groups.n).to_numpy()
    for n, subset in groups[groups.n >= 3].groupby("n"):
        indices = np.random.default_rng(seed).integers(n, size=(2000, n))
        for i in subset.index:
            sample = values[starts[i]:starts[i] + n]
            means = sample[indices].mean(axis=1)
            groups.at[i, "ci_low"], groups.at[i, "ci_high"] = np.quantile(means, [0.025, 0.975])
    return people, groups


def summarize(rows, output: Path, seed=42):
    """Grava tabelas privadas e devolve o recorte global pré-especificado."""
    output = Path(output)
    frame = pd.DataFrame(rows, columns=_COLUMNS)
    if frame.isna().any().any() or not frame.score.between(0, 1).all():
        raise ValueError("Expected complete rows with balanced accuracy in [0, 1]")
    if not frame.phase.isin(["early", "middle", "late"]).all():
        raise ValueError("Invalid phase")
    if frame.duplicated([*_DESIGN, "person", "day", "model"]).any():
        raise ValueError("Duplicate score for a person, day and model")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    summary = {}
    for table, extra, individual, group in (
        (frame, [], "participants", "group"),
        (_pairs(frame), ["comparator"], "paired_participants", "paired_differences"),
    ):
        people, stats = _aggregate(table, [*_DESIGN, "phase", "model", *extra], seed)
        people.to_csv(output / f"{individual}.csv", index=False)
        stats.to_csv(output / f"{group}.csv", index=False)
        selected = stats[
            (stats.phase == "global") & (stats.window == "early_cue")
            & (stats.band == "5-35") & (stats.reference == "original")
        ]
        summary[group] = selected.astype(object).where(selected.notna(), None).to_dict("records")
    return summary
