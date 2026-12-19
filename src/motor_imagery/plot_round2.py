"""Gera a figura MI-12 em PNG e PDF usando apenas o relatório da segunda rodada."""

import argparse
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

MODELS = ["CSP-LDA", "CSP-SVM", "PSD-LR", "MDM", "OAS-TS-LDA", "OAS-TS-SVM",
          "OAS-TS-RBF", "OAS-TS-LR", "Tiny-pretrained-L03-flat", "Tiny-random-L03-flat"]
TESTS = ["Trn1", "BarTrn1", "Trn_to_Bar", "Trn_first_to_later"]


def scores(report):
    with ZipFile(report) as archive, archive.open("group.csv") as stream:
        frame = pd.read_csv(stream)
    selected = frame.query(
        "phase == 'global' and protocol != 'run' and window == 'onset' "
        "and band == '0.1-75' and reference == 'average' and model in @MODELS"
    )
    values = selected.pivot(index="model", columns="experiment", values="score")
    data = values.reindex(index=MODELS, columns=TESTS).to_numpy() * 100
    if not np.isfinite(data).all():
        raise ValueError("Relatório incompleto para a figura dos dez modelos.")
    return data, int(selected.n.min()), int(selected.n.max())


def render(report):
    data, low, high = scores(report)
    n = str(low) if low == high else f"{low}–{high}"
    fig = Figure(figsize=(11, 8.5), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 11), ylim=(0, 8.5))
    ax.axis("off")
    ink, slate, green = "#102f43", "#455f70", "#006653"

    def txt(x, y, s, size=13, c=ink, bold=False, ha="left"):
        ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=c,
                weight="bold" if bold else "normal")

    def line(x, end, y, c="#b7c8d0", w=.7):
        ax.plot([x, end], [y, y], color=c, lw=w)

    txt(.38, 8.1, f"MI-12    /    RODADA 2                 {n} PARTICIPANTES", 11, slate, True)
    txt(.38, 7.61, "Acurácia balanceada por modelo (%)", 23, ink, True)
    txt(.38, 7.14, "0–1 s após a pista   ·   0,1–75 Hz   ·   Referência média   ·   14 canais   ·   200 Hz", 12, slate)
    for j, title in enumerate(["Intrassessão", "Transferência"]):
        x = 3.12 + j * 3.76
        txt(x + 1.86, 6.63, title, 12, slate, True, "center")
        line(x, x + 3.68, 6.43)
    txt(.39, 6.17, "Modelo", 13, ink, True)
    for j, title in enumerate(["Trn1", "BarTrn1", "Trn → Bar", "Entre dias"]):
        txt(4.02 + j * 1.88, 6.17, title, 13, ink, True, "center")
    line(.38, 10.60, 5.94, ink, 1.3)
    cmap = LinearSegmentedColormap.from_list("accuracy", ["#fafbfc", "#d2e8f4", "#85b9d7"])
    for i, name in enumerate(MODELS[:8] + ["UBM Tiny", "UBM Tiny aleatório"]):
        y = 5.665 - i * .443 - (.105 if i >= 8 else 0)
        txt(.39, y, name, 12.7)
        if i == 8:
            line(.38, 10.60, y + .27, ink, .9)
        for j, val in enumerate(data[i]):
            x = 4.02 + 1.88 * j
            best = val == data[:, j].max()
            color = green if best else cmap((val - 50) / 16)
            ax.add_patch(Rectangle((x - .918, y - .209), 1.836, .418, color=color, lw=0))
            txt(x, y, f"{val:.2f}".replace(".", ","), 14, "white" if best else ink, best, "center")
    line(.38, 10.60, 1.31, ink, 1.3)
    ax.add_patch(Rectangle((.39, .89), .16, .16, color=green))
    txt(.66, .97, "Maior acurácia da coluna", 11, green, True)
    txt(4.04, .97, "Acaso = 50%    ·    Comparação exploratória", 11, slate)
    txt(.39, .55, "UBM Tiny e controle aleatório usam a 3ª camada, com todos os tokens concatenados.", 11, slate)
    txt(.39, .25, "A configuração foi escolhida após a exploração dos resultados.", 10, slate)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?")
    parser.add_argument("--open", action="store_true", help="Abrir o PNG no Linux")
    args = parser.parse_args()
    report = args.report or max(Path("results/wap-round2").glob("*/report.zip"), default=None)
    if report is None:
        parser.error("Indique o caminho do report.zip da segunda rodada.")
    fig = render(report)
    for ext in ("pdf", "png"):
        path = report.with_name(f"MI-12-modelos.{ext}")
        fig.savefig(path, dpi=320)
        print(path.resolve())
    if args.open:
        subprocess.run(["xdg-open", str(report.with_name("MI-12-modelos.png").resolve())], check=True)


if __name__ == "__main__":
    main()
