"""Offline checks for the optional cross-project EEG interface."""

import numpy as np
import pytest

from motor_imagery import paired_models


def test_local_checkpoint_does_not_contact_hub(tmp_path):
    assert paired_models._weights(tmp_path) == tmp_path / "model.safetensors"


@pytest.mark.parametrize("name", paired_models.SUPERVISED)
def test_supervised_prediction_uses_training_labels_only(name, monkeypatch):
    pytest.importorskip("braindecode")
    monkeypatch.setattr(paired_models, "EPOCHS", 1)
    epochs = np.random.default_rng(42).standard_normal((28, 7, 200))
    labels = np.tile([0, 1], 12)
    pred, cost = paired_models.predict(name, epochs[:24], labels, epochs[24:], 42)
    assert pred.shape == (4,)
    assert set(pred) <= {0, 1}
    assert cost["train_n"] == 24 and cost["parameters"] > 0


def test_cbramod_preserves_each_channel(tmp_path):
    pytest.importorskip("braindecode")
    from braindecode.models import CBraMod
    from safetensors.torch import save_file

    # Synthetic weights test the interface, never the quality of pretraining.
    mock = CBraMod(n_chans=19, n_outputs=2, n_times=200, sfreq=200)
    save_file(mock.state_dict(), tmp_path / "model.safetensors")
    models, meta = paired_models.cbramod(tmp_path)
    assert len(models) == 1 + len(paired_models.SEEDS)
    assert meta["cbramod_source"] == "local"
    for channels in (7, 9, 14):
        x = np.random.default_rng(channels).standard_normal((2, channels, 200))
        features, _ = paired_models.embed(models[0], x)
        assert features.shape == (2, 200 * channels)
        assert np.isfinite(features).all()
