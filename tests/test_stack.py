"""Small numerical compatibility checks, independent of research datasets."""

import numpy as np
from pyriemann.estimation import Covariances
from scipy.signal import welch
from sklearn.base import clone


def test_signal_and_covariance_interfaces():
    times = np.arange(200) / 200
    signal = np.sin(2 * np.pi * 10 * times)
    frequencies, power = welch(signal, fs=200, nperseg=200)
    assert frequencies[power.argmax()] == 10
    batch = np.random.default_rng(42).normal(size=(2, 3, 200))
    covariances = clone(Covariances(estimator="oas")).fit_transform(batch)
    assert covariances.shape == (2, 3, 3)
    assert np.all(np.linalg.eigvalsh(covariances) > 0)
