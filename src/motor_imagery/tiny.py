"""Frozen UBM Tiny pilot for one-second, 14-channel EEG windows."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mne
import numpy as np
import torch
from mne.io.constants import FIFF


def _random_tiny(seed):
    from universal_brain import launch
    from neuraltrain.pretrain.encoder import load_pretrained_model, wrap_encoder

    brain = launch.build_config(["eeg"], size="tiny")["brain_model_config"]
    spec = dict(kind="continuous", in_dim=2800, shape=[14, 200], frequency=200.0)
    config = json.dumps({"brain_model_config": brain, "feature_specs": {"eeg": spec}})
    with TemporaryDirectory() as folder:
        path = Path(folder)
        (path / "config.json").write_bytes(config.encode())
        model = load_pretrained_model(path, device="eeg", load_weights=False, random_init_seed=seed)
    return wrap_encoder(model, device="eeg"), hashlib.sha256(config.encode()).hexdigest()


def load_tiny(source, seed):
    """Always build the random control. Never substitute it for missing weights."""
    control, digest = _random_tiny(seed)
    encoders = {"Tiny-random": control.requires_grad_(False).eval()}
    release = {"status": "not_requested"}
    status = {
        "Tiny-random": {"status": "loaded", "seed": seed, "config_sha256": digest},
        "Tiny-pretrained": release,
    }
    if source == "random":
        return encoders, status

    from universal_brain import load_encoder

    files = ("config.json", "model.safetensors")
    try:
        if source == "hub":
            from huggingface_hub import model_info, snapshot_download

            repo = "facebook/universal-brain-tiny"
            revision = model_info(repo, revision=os.getenv("UBM_REVISION")).sha
            if not revision:
                raise ValueError("Missing Hub revision")
            release["revision"] = revision
            path = Path(snapshot_download(repo, revision=revision, allow_patterns=list(files)))
        else:
            path = Path(source).expanduser().resolve()
            release["revision"] = None
        release["sha256"] = {}
        for name in files:
            with (path / name).open("rb") as stream:
                release["sha256"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
        brain = json.loads((path / "config.json").read_bytes())["brain_model_config"]
        if brain["encoder_dim"] != 192:
            raise ValueError("Expected Tiny encoder")
        encoder = load_encoder(path, device="eeg", progress=False)
        encoders["Tiny-pretrained"] = encoder.requires_grad_(False).eval()
        release["status"] = "loaded"
    except Exception as exc:
        # Filesystem and Hub messages can contain credentials or private paths.
        release.update(status="unavailable", error=type(exc).__name__)
    return encoders, status


def _positions(info):
    from neuralset.extractors.channels import fsaverage_head_to_mni

    if info["sfreq"] != 200 or info["nchan"] != 14 or set(info.get_channel_types()) != {"eeg"}:
        raise ValueError("Expected 14 EEG channels at 200 Hz")
    if any(ch["coord_frame"] != FIFF.FIFFV_COORD_HEAD for ch in info["chs"]):
        raise ValueError("Expected head coordinates")
    head = np.stack([ch["loc"][:3] for ch in info["chs"]])
    if not np.isfinite(head).all() or (np.linalg.norm(head, axis=1) == 0).any():
        raise ValueError("Missing EEG coordinates")
    xyz = mne.transforms.apply_trans(fsaverage_head_to_mni(), head)
    if np.abs(xyz).max() >= 0.2 or len(np.unique(xyz, axis=0)) != 14:
        raise ValueError("Invalid MNI coordinates in meters")
    return torch.as_tensor(xyz, dtype=torch.float32)


@torch.inference_mode()
def features(encoder, x, info, batch_size=32):
    """Median/IQR per trial and channel, clipping at ±20, then global token mean."""
    if x.ndim != 3 or x.shape[1:] != (14, 200) or not len(x) or batch_size < 1:
        raise ValueError("Expected nonempty N × 14 × 200 windows and positive batch size")
    positions = _positions(info)
    encoder.eval()
    device = next(encoder.parameters()).device
    result = []
    for start in range(0, len(x), batch_size):
        batch = x[start:start + batch_size]
        if not np.isfinite(batch).all():
            raise ValueError("Nonfinite EEG")
        low, center, high = np.percentile(batch, [25, 50, 75], axis=-1, keepdims=True)
        if np.any(high <= low):
            raise ValueError("Zero channel IQR")
        scaled = np.clip((batch - center) / (high - low), -20, 20)
        tokens = encoder(
            x=torch.as_tensor(scaled, dtype=torch.float32, device=device),
            channel_positions=positions.to(device).repeat(len(batch), 1, 1),
        )
        if tokens.shape != (len(batch), 28, 192) or not torch.isfinite(tokens).all():
            raise ValueError("Unexpected Tiny EEG tokens")
        result.append(tokens.mean(dim=1).cpu().numpy())
    return np.concatenate(result)
