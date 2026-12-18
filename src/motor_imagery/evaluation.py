"""Avaliação intrassessão com uma predição fora do treino por tentativa."""

from time import perf_counter

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from .datasets.core import validated
from .datasets.groups import intra_session_splits


def _metrics(y, predictions, auc):
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "accuracy": float(accuracy_score(y, predictions)),
        "roc_auc": float(auc),
        "kappa": float(cohen_kappa_score(y, predictions)),
        "f1": float(f1_score(y, predictions, pos_label=1)),
        "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
    }


def _scores(model, x):
    """Orienta as margens ou probabilidades para a mão direita (classe 1)."""
    classes = np.asarray(model.classes_)
    if not np.array_equal(np.sort(classes), [0, 1]):
        raise ValueError("Expected classes 0 and 1")
    positive = classes.tolist().index(1)
    if hasattr(model, "decision_function"):
        margins = np.asarray(model.decision_function(x))
        return margins if positive == 1 else -margins
    return np.asarray(model.predict_proba(x))[:, positive]


def _evaluate_model(estimator, x, y, splits):
    oof = np.empty_like(y)
    folds = []
    for train, test in splits:
        model = clone(estimator)
        x_train, x_test, y_train = x[train], x[test], y[train]
        start = perf_counter()
        model.fit(x_train, y_train)
        fitted = perf_counter()
        predictions = np.asarray(model.predict(x_test))
        scores = _scores(model, x_test)
        finished = perf_counter()
        if predictions.shape != test.shape or not np.isin(predictions, [0, 1]).all():
            raise ValueError("Expected one binary prediction per trial")
        if scores.shape != test.shape or not np.isfinite(scores).all():
            raise ValueError("Expected one finite score per trial")
        oof[test] = predictions
        folds.append({
            "predictions": oof[test].tolist(),
            "scores": scores.astype(float).tolist(),
            "fit_s": fitted - start,
            "predict_s": finished - fitted,
            "metrics": _metrics(y[test], oof[test], roc_auc_score(y[test], scores)),
        })

    # Margens obtidas de ajustes diferentes podem ter escalas distintas.
    mean_auc = np.mean([fold["metrics"]["roc_auc"] for fold in folds])
    return {"metrics": _metrics(y, oof, mean_auc), "folds": folds}


def evaluate(trials, models, seed=42):
    """Avalia estimadores sklearn em uma sessão com os mesmos folds.

    Os índices referem-se à ordem das tentativas de entrada. Forneça uma
    janela por tentativa incluída. A semente controla a partição por
    tentativa. Fixe o estado aleatório de cada estimador ao construí-lo.
    """
    if not models:
        raise ValueError("Expected at least one model")
    trials = list(validated(trials))
    first = trials[0]
    for trial in trials:
        if trial.exclusions:
            raise ValueError("Expected only included trials")
        if (
            trial.info.ch_names != first.info.ch_names
            or trial.info["sfreq"] != first.info["sfreq"]
            or trial.time_origin != first.time_origin
            or abs(trial.tmin - first.tmin) * first.info["sfreq"] > 0.5
            or trial.data.shape != first.data.shape
        ):
            raise ValueError("Inconsistent montage or time grid")

    y = np.array([trial.label for trial in trials], dtype=int)
    splits = intra_session_splits([t.key for t in trials], y, seed=seed)
    by_run = all(
        {trials[i].run for i in train}.isdisjoint(trials[i].run for i in test)
        for train, test in splits
    )
    x = np.stack([t.data for t in trials])
    results = {}
    for name, estimator in models.items():
        try:
            results[name] = _evaluate_model(estimator, x, y, splits)
        except Exception as exc:
            # Um modelo inviável não invalida a avaliação dos outros.
            results[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "seed": int(seed),
        "protocol": "run" if by_run else "trial",
        "labels": y.tolist(),
        "splits": [{"train": train.tolist(), "test": test.tolist()} for train, test in splits],
        "models": results,
    }
