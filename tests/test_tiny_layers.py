"""Verify the official random Tiny encoder layout with synthetic inputs."""

import mne
import numpy as np

from motor_imagery.tiny import features, load_tiny
from motor_imagery.tiny_layers import extract


def test_tiny_layers_and_channel_order(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    encoder = load_tiny("random", 42)[0]["Tiny-random"]
    info = mne.create_info("Fp1 Fp2 F3 F4 Fz C3 C4 Cz P3 P4 Pz O1 O2 Oz".split(), 200, "eeg")
    info.set_montage("colin27_1020")
    rng = np.random.default_rng(42)
    for length in (200, 300, 400):
        x = rng.normal(0, 1e-6, (3, 14, length))
        result = extract(encoder, x, info, batch_size=2)
        assert len(result) == 9
        if length == 200:
            np.testing.assert_allclose(result["L12-global"], features(encoder, x, info, 2))
        order = rng.permutation(14)
        encoder.max_batch_size = 1
        shuffled = extract(encoder, x[:, order], mne.pick_info(info, order))
        encoder.max_batch_size = None
        for layer in ("L03", "L06", "L12"):
            tokens = result[layer + "-flat"].reshape(3, 14, length // 100, 192)
            np.testing.assert_allclose(
                tokens.mean(2).reshape(3, -1), result[layer + "-channel"], atol=1e-5
            )
            np.testing.assert_allclose(
                tokens[:, order].reshape(3, -1), shuffled[layer + "-flat"], atol=1e-4, rtol=1e-4
            )
        assert not np.allclose(result["L03-flat"], result["L06-flat"])
    assert not any(layer._forward_hooks for layer in encoder.model.encoder.layers.values())
