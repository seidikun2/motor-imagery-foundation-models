"""Figura agregada de calibração e transferência para MI-12."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

_STYLES = {
    "Tiny-pretrained-L03-flat": ("UBM Tiny · pretrained", "#0072B2", "o"),
    "Tiny-random-L03-flat": ("UBM Tiny · random", "#D55E00", "s"),
    "OAS-TS-LR": ("OAS-TS-LR", "#00785C", "^"),
    "PSD-LR": ("PSD-LR", "#8C5286", "D"),
}
_TESTS = ["Trn_to_Bar", "First_to_Trn", "Previous_to_Trn"]
_SIZES = ["1", "2", "5", "10", "20", "40", "full"]
_INK = "#183448"


def plot(root):
    """Use only the onset results, leaving gaps where estimates are unavailable."""
    root = Path(root)
    table = pd.read_csv(root / "group.csv", dtype={"size": str})
    data = table[(table.window == "onset") & table.model.isin(_STYLES)
                 & table.experiment.isin(_TESTS)]
    fig = Figure(figsize=(12, 5.6), facecolor="white")
    fig.subplots_adjust(left=.075, right=.98, bottom=.245, top=.7, wspace=.16)
    left, right = fig.subplots(1, 2, sharey=True)
    fig.text(.055, .9, "MI-12    /    Calibration and transfer", color=_INK,
             fontsize=19, weight="bold")
    for ax, title in zip((left, right), ("A    Same-day transfer to bar control",
                                        "B    Full training session"), strict=True):
        ax.set_title(title, loc="left", pad=12, weight="bold", color=_INK)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#BDCDD7")
        ax.tick_params(length=0, pad=7, colors=_INK)
        ax.grid(axis="y", color="#E4EBEF", linewidth=.8)
        ax.axhline(50, color="#637986", linestyle="--", linewidth=1)
        ax.set_axisbelow(True)
    left.set_ylabel("Balanced accuracy (%)", color=_INK, labelpad=10)
    left.set_xticks(range(7), [*_SIZES[:-1], "All"])
    left.set_xlabel("Open-loop training trials per class", labelpad=8, color=_INK)
    left.set_xlim(-.4, 6.4)
    left.axvline(5.5, color="#BDCDD7", lw=1)
    right.set_xticks(range(3), ["Same day\nBar control", "First day\n→ later day",
                                "Previous day\n→ next day"])
    right.set_xlim(-.5, 2.5)
    legend = []
    for i, (name, (label, color, marker)) in enumerate(_STYLES.items()):
        model = data[data.model == name]
        if model.empty:
            continue
        style = dict(marker=marker, markersize=6, color=color, markeredgecolor="white",
                     markeredgewidth=.6)
        legend.append(Line2D([], [], label=label, linestyle="none", **style))
        curve = model[model.experiment == _TESTS[0]].set_index("size").reindex(_SIZES)
        scores = curve.score.to_numpy(float) * 100
        left.plot(range(6), scores[:-1], linewidth=1.6, **style)
        left.plot(6, scores[-1], **style)
        full = model[model["size"] == "full"].set_index("experiment").reindex(_TESTS)
        x = np.arange(3) + (i - 1.5) * .14
        ci = full[["ci_low", "ci_high"]].to_numpy(float) * 100
        valid = np.isfinite(ci).all(axis=1)
        if valid.any():
            right.vlines(x[valid], ci[valid, 0], ci[valid, 1], color=color, lw=1.7)
        right.plot(x, full.score.to_numpy(float) * 100, linestyle="none", **style)
    if legend:
        fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.05, .87),
                   ncol=len(legend), frameon=False, labelcolor=_INK)
    for ax in (left, right):
        if not any(np.isfinite(line.get_ydata()).any() for line in ax.lines[1:]):
            ax.text(.5, .65, "No estimates available", transform=ax.transAxes,
                    ha="center", color=_INK)
    fig.text(.055, .075, "0–1 s after cue    •    UBM Tiny uses all layer 3 tokens    •    "
             "Dashed line = 50% chance", color=_INK, fontsize=10)
    fig.text(.055, .03, "Means across participants. Vertical bars show pointwise 95% "
             "bootstrap intervals when available (n ≥ 3).", color=_INK, fontsize=10)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(root / f"MI-12.{ext}", dpi=320)
