"""Resumos intrassessão com peso igual para cada pessoa."""

from pathlib import Path

import numpy as np
import pandas as pd

_PANEL = ["dataset", "condition", "protocol"]
_GROUP = [*_PANEL, "model"]
_METRICS = ["balanced_accuracy", "accuracy", "roc_auc", "kappa", "f1"]
_CI = ["balanced_accuracy_ci_low", "balanced_accuracy_ci_high"]


def _interval(values, seed):
    """IC percentil da média. Reamostra pessoas, nunca folds ou sessões."""
    if len(values) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(2000, len(values))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def _plot(participants, group, output, seed):
    from matplotlib.figure import Figure

    panels = group.groupby(_PANEL)
    fig = Figure(figsize=(8, 1 + 1.15 * len(panels) + 0.45 * len(group)),
                 layout="constrained", facecolor="white")
    axes = fig.subplots(len(panels), 1, squeeze=False)[:, 0]
    rng = np.random.default_rng(seed)
    scores = participants.set_index(_GROUP).balanced_accuracy.sort_index()
    for ax, (key, table) in zip(axes, panels):
        dataset, condition, protocol = key
        split = {"run": "Held-out runs", "trial": "Held-out trials"}[protocol]
        ax.set_title(f"{dataset.upper()}   /   {condition}   /   {split}", loc="left")
        ax.axvline(50, color="0.5", linestyle="--", linewidth=1)
        labels = []
        for y, row in enumerate(table.itertuples()):
            values = scores.loc[[(*key, row.model)]].to_numpy() * 100
            ax.scatter(values, y + rng.uniform(-0.2, 0.2, row.n), color="#0072B2",
                       alpha=0.55, s=22, label="Participant" if y == 0 else None)
            if row.n >= 3:
                ax.hlines(y, 100 * row.balanced_accuracy_ci_low,
                          100 * row.balanced_accuracy_ci_high, color="black", linewidth=2)
            ax.scatter(100 * row.balanced_accuracy, y, marker="D", s=38,
                       color="#E69F00", edgecolor="black", zorder=3,
                       label="Mean" if y == 0 else None)
            labels.append(f"{row.model}  (n={row.n})")
        ax.set_yticks(range(len(labels)), labels)
        ax.set(xlim=(-1, 101), ylim=(len(labels) - 0.5, -0.5))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1), frameon=False, ncol=2)
    axes[-1].set_xlabel("Balanced accuracy (%)    |    Bars show 95% bootstrap CIs for n ≥ 3")
    fig.savefig(output / "balanced_accuracy.png", dpi=300)


def summarize(rows, output: Path, seed=42):
    """Agrega sessões válidas da mesma pessoa antes das estatísticas de grupo."""
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    by_subject = [*_GROUP, "subject"]
    session = pd.DataFrame(rows, columns=[*by_subject, "session", *_METRICS])
    if session.duplicated([*by_subject, "session"]).any():
        raise ValueError("Duplicate session for the same participant and model")
    if session.isna().any().any() or not np.isfinite(session[_METRICS].to_numpy(float)).all():
        raise ValueError("Expected complete successful sessions with finite metrics")

    means = {metric: (metric, "mean") for metric in _METRICS}
    participants = session.groupby(by_subject, as_index=False).agg(
        n_sessions=("session", "size"), **means
    )
    summaries = []
    for key, people in participants.groupby(_GROUP):
        values = people.balanced_accuracy.to_numpy()
        summaries.append([*key, len(values), *people[_METRICS].mean(), *_interval(values, seed)])
    group = pd.DataFrame(summaries, columns=[*_GROUP, "n", *_METRICS, *_CI])
    participants.to_csv(output / "participants.csv", index=False)
    group.to_csv(output / "group.csv", index=False)
    if not group.empty:
        _plot(participants, group, output, seed)
