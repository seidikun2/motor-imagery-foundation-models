"""Controles sintéticos para as oito pipelines convencionais."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score

from motor_imagery.baselines import make_models


def _epochs(seed, size, signal=True):
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.arange(size) % 2)
    x = rng.normal(size=(size, 9, 300))
    if signal:
        phase = rng.uniform(0, 2 * np.pi, (size, 1))
        x[np.arange(size), y] += 3 * np.sin(2 * np.pi * 10 * np.arange(300) / 200 + phase)
    # Canal interpolado e referência média diminuem o posto da matriz.
    x[:, -1] = (x[:, 2] + x[:, 3]) / 2
    x -= x.mean(axis=1, keepdims=True)
    return x * 1e-6, y


def test_model_suite_and_null_control():
    models = make_models(200)
    assert list(models) == [
        "CSP-LDA", "CSP-SVM", "OAS-TS-LDA", "OAS-TS-SVM", "OAS-TS-RBF",
        "OAS-TS-LR", "MDM", "PSD-LR",
    ]
    train, labels = _epochs(1, 80)
    test, truth = _epochs(2, 40)
    null_train, null_labels = _epochs(3, 80, signal=False)
    null_test, null_truth = _epochs(4, 200, signal=False)
    for name, model in models.items():
        model.fit(train, labels)
        predictions = model.predict(test)
        assert balanced_accuracy_score(truth, predictions) > 0.9, name
        score = model.decision_function if hasattr(model, "decision_function") else model.predict_proba
        assert np.isfinite(score(test)).all(), name
        # A inferência de uma tentativa independe do restante do lote de teste.
        np.testing.assert_allclose(score(test[:1]), score(test)[:1], rtol=1e-6, atol=1e-8)
        null = clone(model).fit(null_train, null_labels)
        assert 0.35 < balanced_accuracy_score(null_truth, null.predict(null_test)) < 0.65, name


def test_welch_bands():
    t = np.arange(200) / 200
    x = np.sin(2 * np.pi * np.array([10, 20])[:, None] * t)[None] * 1e-6
    features = make_models(200)["PSD-LR"][:2].fit_transform(x)
    np.testing.assert_allclose(np.exp(features), [[0.5, 0, 0, 0.5]], atol=1e-12)


def test_invalid_input():
    with pytest.raises(ValueError):
        make_models(50)
    for model in make_models(200).values():
        with pytest.raises(ValueError, match="variação"):
            model.fit(np.zeros((4, 8, 200)), [0, 0, 1, 1])


def test_high_dimensional_lda():
    # 60 canais resultam em 1830 variáveis para 24 tentativas de treino.
    x = np.random.default_rng(42).standard_normal((26, 60, 200)) * 1e-6
    x[:, -1] = (x[:, 2] + x[:, 3]) / 2
    model = make_models(200)["OAS-TS-LDA"].fit(x[:24], np.arange(24) % 2)
    assert model[-1].n_features_in_ == 1830
    assert not hasattr(model[-1], "covariance_")
    assert np.isfinite(model.decision_function(x[24:])).all()
