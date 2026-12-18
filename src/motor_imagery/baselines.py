"""Modelos para EEG em volts com eixos (tentativas, canais, amostras)."""

import numpy as np
from mne.decoding import CSP
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC


def _microvolts(x):
    """Usar escala numérica adequada também nas operações com covariâncias."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or not x.size or not np.isfinite(x).all():
        raise ValueError("Esperado EEG finito (tentativas, canais, amostras)")
    if np.any(np.ptp(x, axis=-1).max(axis=1) == 0):
        raise ValueError("Tentativa sem variação temporal")
    return x * 1e6


def _log_bandpower(x, sfreq):
    """Log da potência absoluta por canal em mu [8, 13) e beta [13, 30] Hz."""
    n = min(x.shape[-1], round(sfreq))
    if n < sfreq / 2:
        raise ValueError("Welch requer pelo menos 0,5 s de sinal")
    freqs, density = welch(x, fs=sfreq, nperseg=n, noverlap=n // 2, window="hann")
    masks = [(freqs >= 8) & (freqs < 13), (freqs >= 13) & (freqs <= 30)]
    power = np.concatenate([density[..., mask].sum(axis=-1) for mask in masks], axis=1)
    return np.log(np.maximum(power * (sfreq / n), np.finfo(float).tiny))


def make_models(sfreq: float, seed: int = 42) -> dict[str, Pipeline]:
    """Criar pipelines independentes. Chamar fit somente no treino de cada divisão."""
    if not np.isfinite(sfreq) or sfreq < 60:
        raise ValueError("Frequência insuficiente para a banda beta")

    def csp(classifier):
        return make_pipeline(
            FunctionTransformer(_microvolts),
            CSP(n_components=6, reg="oas", log=True, rank=None),
            StandardScaler(),
            classifier,
        )

    def tangent(classifier):
        return make_pipeline(
            FunctionTransformer(_microvolts),
            Covariances(estimator="oas"),
            TangentSpace(metric="riemann", tsupdate=False),
            StandardScaler(),
            classifier,
        )

    def logistic():
        return LogisticRegression(C=1, max_iter=2000, random_state=seed)

    # SVD evita montar a matriz de covariância entre as C(C+1)/2 variáveis.
    return {
        "CSP-LDA": csp(LinearDiscriminantAnalysis(solver="svd")),
        "CSP-SVM": csp(SVC(kernel="linear", C=1)),
        "OAS-TS-LDA": tangent(LinearDiscriminantAnalysis(solver="svd")),
        "OAS-TS-SVM": tangent(SVC(kernel="linear", C=1)),
        "OAS-TS-RBF": tangent(SVC(kernel="rbf", C=1, gamma="scale")),
        "OAS-TS-LR": tangent(logistic()),
        "MDM": make_pipeline(
            FunctionTransformer(_microvolts), Covariances(estimator="oas"), MDM(metric="riemann")
        ),
        "PSD-LR": make_pipeline(
            FunctionTransformer(_microvolts),
            FunctionTransformer(_log_bandpower, kw_args={"sfreq": sfreq}),
            StandardScaler(),
            logistic(),
        ),
    }
