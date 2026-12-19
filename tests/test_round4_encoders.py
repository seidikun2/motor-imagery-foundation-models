"""Offline UBM scale, seed, checkpoint and intermediate-token checks."""

import json

import mne
import numpy as np
import pytest

from motor_imagery import round4_encoders as enc
from motor_imagery.tiny import load_tiny
from motor_imagery.tiny_layers import extract as tiny_extract


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    info = mne.create_info("Fp1 Fp2 F3 F4 Fz C3 C4 Cz P3 P4 Pz O1 O2 Oz".split(), 200, "eeg")
    info.set_montage("colin27_1020")
    return np.random.default_rng(42).normal(size=(2, 14, 200)), info


@pytest.mark.parametrize("size", ["xtiny", "tiny", "small", "base"])
def test_scales(batch, size):
    encoder, status = enc.load(size, 42, "random")
    assert not encoder.training and not any(p.requires_grad for p in encoder.parameters())
    assert status["encoder_parameters"] > 0
    values = enc.extract(encoder, *batch)
    assert values.shape == (2, status["features"]) and values.dtype == np.float32
    assert not np.allclose(values[0], values[1])
    encoder.max_batch_size = 1
    np.testing.assert_allclose(enc.extract(encoder, *batch), values, atol=1e-4, rtol=1e-4)
    if size == "tiny":
        previous = load_tiny("random", 42)[0]["Tiny-random"]
        np.testing.assert_allclose(tiny_extract(previous, *batch)["L03-flat"], values)
    assert not any(layer._forward_hooks for layer in encoder.model.encoder.layers.values())


def test_seed_and_local_release(batch, tmp_path):
    a, sa = enc.load("xtiny", 42, "random")
    b, sb = enc.load("xtiny", 77, "random")
    assert sa == enc.load("xtiny", 42, "random")[1]
    assert sa["weights_sha256"] != sb["weights_sha256"]
    assert not np.allclose(enc.extract(a, *batch), enc.extract(b, *batch))
    from universal_brain import launch
    from safetensors.torch import save_file

    brain = launch.build_config(["eeg"], size="xtiny")["brain_model_config"]
    spec = dict(kind="continuous", in_dim=2800, shape=[14, 200], frequency=200.0)
    config = {"brain_model_config": brain, "feature_specs": {"eeg": spec}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(FileNotFoundError):
        enc.load("xtiny", 42, tmp_path)
    save_file(a.model.state_dict(), tmp_path / "model.safetensors")
    loaded, sl = enc.load("xtiny", 0, tmp_path)
    assert sl["source"] == "local" and sl["seed"] is None
    np.testing.assert_allclose(enc.extract(loaded, *batch), enc.extract(a, *batch))
    with pytest.raises(ValueError, match="Expected UBM"):
        enc.load("base", 42, tmp_path)


def test_hub_pins_once(monkeypatch, tmp_path):
    import huggingface_hub as hub
    from huggingface_hub import constants
    from types import SimpleNamespace

    monkeypatch.setattr(constants, "HF_HOME", str(tmp_path))
    monkeypatch.setattr(hub, "model_info", lambda repo: SimpleNamespace(sha="a"*40))
    revisions = []

    def snapshot(**kwargs):
        revisions.append(kwargs["revision"])
        return str(tmp_path)

    for name in ("config.json", "model.safetensors"):
        (tmp_path / name).touch()
    monkeypatch.setattr(hub, "snapshot_download", snapshot)
    enc._hub("small")
    monkeypatch.setattr(hub, "model_info", lambda repo: pytest.fail("unexpected network call"))
    enc._hub("small")
    enc._hub("tiny")
    assert revisions == ["a"*40, "a"*40, enc.REVISION]
