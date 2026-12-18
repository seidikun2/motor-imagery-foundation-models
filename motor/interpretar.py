"""Perturbação no teste com o modelo já ajustado."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from dados import FS


def perturbacoes(x, nomes):
    for j, nome in enumerate(nomes):
        z = x.copy()
        z[:, j] = 0
        yield "canal", nome, z
    for j in range(3):
        z = x.copy()
        z[..., j*100:(j+1)*100] = 0
        yield "tempo", f"{.5+j/2:.1f}–{1+j/2:.1f} s", z
    f = np.fft.rfftfreq(x.shape[-1], 1/FS)
    for a,b in [(5,8), (8,13), (13,30), (30,35)]:
        spec = np.fft.rfft(x)
        spec[..., (f>=a)&(f<b)] = 0
        yield "banda", f"{a}–{b} Hz", np.fft.irfft(spec, n=x.shape[-1])


def explicar(modelo, x, y, nomes, original):
    base = balanced_accuracy_score(y, original>0)
    for eixo, item, z in perturbacoes(x, nomes):
        novo = modelo.decision_function(z)
        queda = base - balanced_accuracy_score(y, novo>0)
        margem = (original-novo)*(2*y-1)
        yield dict(eixo=eixo, item=item, queda_pp=100*queda,
                   esquerda=margem[y==0].mean(), direita=margem[y==1].mean())


def figura(tab, nomes, arquivo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne
    from modelos import info_eeg
    fig, axes = plt.subplots(1,3,figsize=(12,4),layout="constrained")
    canais = tab[tab.eixo=="canal"].set_index("item").loc[nomes].queda_pp.to_numpy()
    lim = max(1, abs(canais).max())
    try:
        im, _ = mne.viz.plot_topomap(canais, info_eeg(nomes), axes=axes[0],
                    cmap="RdBu_r", vlim=(-lim,lim), contours=0, show=False,
                    extrapolate="local")
        fig.colorbar(im,ax=axes[0],shrink=.65)
    except (ValueError, RuntimeError):
        axes[0].barh(nomes,canais)
    axes[0].set_title("Canal")
    for ax, eixo in zip(axes[1:], ["tempo","banda"]):
        t = tab[tab.eixo==eixo]
        ax.barh(t.item, t.queda_pp, color=np.where(t.queda_pp>=0,"#ad4736","#276c92"))
        ax.axvline(0,color="black",lw=.8)
        ax.set_title(eixo.capitalize())
    fig.suptitle("Queda de acurácia balanceada após remoção (p.p.)")
    fig.savefig(arquivo,dpi=160)
    plt.close(fig)
