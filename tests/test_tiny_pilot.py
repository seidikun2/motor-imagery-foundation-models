"""Synthetic pilot verification without downloading any weights."""

import json

import mne
import numpy as np
import pytest

from motor_imagery.tiny import features, load_tiny


def test_frozen_real_tiny_batches(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    models, status = load_tiny(tmp_path / "private-path", 42)
    assert list(models) == ["Tiny-random"]
    assert status["Tiny-pretrained"]["error"] == "FileNotFoundError"
    assert "private-path" not in json.dumps(status)
    encoder = models["Tiny-random"]
    assert not encoder.training and not any(p.requires_grad for p in encoder.parameters())
    info = mne.create_info("Fp1 Fp2 F3 F4 Fz C3 C4 Cz P3 P4 Pz O1 O2 Oz".split(), 200, "eeg")
    info.set_montage("colin27_1020")
    x = np.random.default_rng(42).normal(0, 1e-6, (3, 14, 200))
    actual = features(encoder, x, info, batch_size=2)
    assert actual.shape == (3, 192)
    assert not np.allclose(actual[0], actual[1])
    expected = features(encoder, 2 * x + 1e-6, info, batch_size=1)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="IQR"):
        features(encoder, np.zeros_like(x), info)
    with pytest.raises(ValueError, match="coordinates"):
        features(encoder, x, mne.create_info(info.ch_names, 200, "eeg"))
