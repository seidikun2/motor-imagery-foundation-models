"""Integration with official UBM. No participant recordings or training."""

import json
import os
from pathlib import Path

import mne
import numpy as np
import pytest
import torch


@pytest.fixture
def eeg(tmp_path, monkeypatch):
    # NeuralSet 0.5 creates ~/.cache/neuralset at import, even for synthetic EEG.
    monkeypatch.setenv("HOME", str(tmp_path))
    import universal_brain  # register CPU-compatible kernels before NeuralTrain
    from neuralset.extractors.channels import fsaverage_head_to_mni

    assert "tiny" in universal_brain.SIZES
    info = mne.create_info(["C3", "Cz", "C4"], 200, "eeg")
    info.set_montage("colin27_1020")
    head = np.stack([channel["loc"][:3] for channel in info["chs"]])
    xyz = mne.transforms.apply_trans(fsaverage_head_to_mni(), head)
    assert np.isfinite(xyz).all() and np.abs(xyz).max() < 0.2
    assert xyz[0, 0] < xyz[1, 0] < xyz[2, 0]
    return {
        "x": torch.randn(2, 3, 200, generator=torch.Generator().manual_seed(42)),
        "channel_positions": torch.tensor(xyz, dtype=torch.float32).repeat(2, 1, 1),
    }


def check_tokens(encoder, eeg):
    encoder.requires_grad_(False).eval()
    with torch.inference_mode():
        tokens = encoder(**eeg)
    assert tokens.shape == (2, 6, 192)
    assert torch.isfinite(tokens).all()
    assert not torch.allclose(tokens[0], tokens[1])
    return tokens


def test_random_tiny_roundtrip(eeg, tmp_path):
    """Build the official Tiny EEG configuration, save and reload random weights."""
    from universal_brain import launch, load_encoder
    from neuraltrain.pretrain.encoder import load_pretrained_model, wrap_encoder
    from safetensors.torch import save_file

    brain = launch.build_config(["eeg"], size="tiny")["brain_model_config"]
    spec = dict(kind="continuous", in_dim=600, shape=[3, 200], frequency=200.0)
    config = {"brain_model_config": brain, "feature_specs": {"eeg": spec}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    model = load_pretrained_model(tmp_path, device="eeg", load_weights=False,
                                  random_init_seed=42)
    save_file(model.state_dict(), tmp_path / "model.safetensors")
    expected = check_tokens(wrap_encoder(model, device="eeg"), eeg)
    actual = check_tokens(load_encoder(tmp_path, device="eeg"), eeg)
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not os.getenv("UBM_TINY"), reason="Set UBM_TINY=hub or a local release directory")
def test_pretrained_tiny(eeg):
    """Fail on unavailable weights when explicitly requested. Never fall back."""
    from universal_brain import load_encoder

    source = os.environ["UBM_TINY"]
    if source == "hub":
        from huggingface_hub import model_info

        revision = model_info("facebook/universal-brain-tiny",
                              revision=os.getenv("UBM_REVISION")).sha
        assert revision
        print("facebook/universal-brain-tiny", revision)
        encoder = load_encoder("tiny", device="eeg", revision=revision)
    else:
        folder = Path(source)
        assert (folder / "model.safetensors").is_file()
        assert (folder / "config.json").is_file()
        encoder = load_encoder(folder, device="eeg")
    check_tokens(encoder, eeg)
