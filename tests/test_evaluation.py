import json
from dataclasses import replace

import mne
import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier

from motor_imagery.datasets import Trial
from motor_imagery.evaluation import evaluate


@pytest.fixture
def trials():
    info = mne.create_info(["C3", "C4"], 200, "eeg")
    return [
        Trial("synthetic", "S", 1, run, i, "LR", 769 + label, label,
              np.full((2, 10), score * 1e-6), info, 0.5, "target")
        for i, (run, label, score) in enumerate([
            ("A", 0, -3), ("A", 1, -2),
            ("B", 0, 2), ("B", 1, 3), ("B", 1, 3), ("B", 1, 3),
        ])
    ]


class MarginClassifier(BaseEstimator):
    def fit(self, x, y):
        assert not hasattr(self, "classes_")
        self.classes_ = np.unique(y)
        self.training_sign_ = np.sign(x[0, 0, 0])
        assert (np.sign(x) == self.training_sign_).all()
        return self

    def predict(self, x):
        assert (np.sign(x) != self.training_sign_).all()
        return (x[:, 0, 0] > 0).astype(int)

    def decision_function(self, x):
        return x[:, 0, 0]


def test_common_splits_oof_metrics_and_per_fold_auc(trials):
    original = MarginClassifier()
    result = evaluate(trials, {"margin": original, "constant": DummyClassifier()})
    json.dumps(result, allow_nan=False)
    assert not hasattr(original, "classes_")
    assert result["protocol"] == "run"
    assert result["splits"] == [
        {"train": [2, 3, 4, 5], "test": [0, 1]},
        {"train": [0, 1], "test": [2, 3, 4, 5]},
    ]
    margin = result["models"]["margin"]
    # Within-run ranking is perfect, but pooled scores mix different offsets.
    assert margin["metrics"] == {
        "balanced_accuracy": 0.625, "accuracy": 4 / 6, "roc_auc": 1,
        "kappa": pytest.approx(0.25), "f1": 0.75, "confusion_matrix": [[1, 1], [1, 3]],
    }
    assert margin["folds"][0]["predictions"] == [0, 0]
    assert margin["folds"][1]["metrics"]["accuracy"] == 0.75
    constant = result["models"]["constant"]
    assert constant["folds"][0]["scores"] == [0.75, 0.75]
    assert constant["metrics"]["roc_auc"] == 0.5
    for model in result["models"].values():
        for fold, split in zip(model["folds"], result["splits"], strict=True):
            assert len(fold["scores"]) == len(fold["predictions"]) == len(split["test"])
            assert fold["fit_s"] >= 0 and fold["predict_s"] >= 0


def test_single_run_and_failure_isolation(trials):
    trials = [replace(t, run="A") for t in trials]
    models = {"broken": DummyClassifier(strategy="wrong"), "ok": DummyClassifier()}
    result = evaluate(trials, models, seed=7)
    assert result["protocol"] == "trial"
    assert result["splits"] == evaluate(trials, models, seed=7)["splits"]
    assert "error" in result["models"]["broken"]
    assert result["models"]["ok"]["metrics"]["balanced_accuracy"] == 0.5


@pytest.mark.parametrize("changes", [
    {"exclusions": ("artifact",)},
    {"session": 2},
    {"tmin": 1.0},
    {"info": mne.create_info(["C4", "C3"], 200, "eeg")},
    {"data": np.ones((2, 4))},
])
def test_invalid_trials_fail_before_training(trials, changes):
    trials[-1] = replace(trials[-1], **changes)
    with pytest.raises(ValueError):
        evaluate(trials, {"dummy": DummyClassifier()})
