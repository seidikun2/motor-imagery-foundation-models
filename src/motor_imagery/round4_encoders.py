"""Frozen UBM EEG encoders for MI-12, using the official v0.1 implementation."""

import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .round2 import REVISION
from .tiny import _positions
from .tiny_layers import _forward

SIZES = {"xtiny": (6, 128), "tiny": (12, 192), "small": (12, 384), "base": (12, 768)}
_FILES = ("config.json", "model.safetensors")


def _hub(size):
    from huggingface_hub import constants, model_info, snapshot_download

    repo = f"facebook/universal-brain-{size}"
    pin = Path(constants.HF_HOME) / "motor_imagery" / "round4" / f"{size}.txt"
    if size == "tiny":
        revision = REVISION
    elif pin.is_file():
        revision = pin.read_text().strip()
    else:
        revision = model_info(repo).sha
    if not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
        raise ValueError(f"Expected immutable commit SHA for {size}")
    kwargs = dict(repo_id=repo, revision=revision, allow_patterns=list(_FILES))
    try:
        path = Path(snapshot_download(**kwargs, local_files_only=True))
        if not all((path / name).is_file() for name in _FILES):
            raise FileNotFoundError
    except (OSError, ValueError):
        path = Path(snapshot_download(**kwargs))
    if size != "tiny" and not pin.exists():
        pin.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with pin.open("x") as stream:
            stream.write(revision + "\n")
    return path, revision


def _random(size, seed):
    from universal_brain import launch
    from neuraltrain.pretrain.encoder import load_pretrained_model, wrap_encoder

    brain = launch.build_config(["eeg"], size=size)["brain_model_config"]
    spec = dict(kind="continuous", in_dim=2800, shape=[14, 200], frequency=200.0)
    config = json.dumps({"brain_model_config": brain, "feature_specs": {"eeg": spec}}).encode()
    with TemporaryDirectory() as folder:
        path = Path(folder)
        (path / "config.json").write_bytes(config)
        model = load_pretrained_model(path, device="eeg", load_weights=False, random_init_seed=seed)
    encoder = wrap_encoder(model, device="eeg")
    state = hashlib.sha256()
    for name, tensor in sorted(encoder.state_dict().items()):
        state.update(name.encode())
        state.update(tensor.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy())
    return encoder, hashlib.sha256(config).hexdigest(), state.hexdigest()


def load(size, seed, source):
    """Fail on unavailable checkpoints. Local paths must be individual releases."""
    if size not in SIZES:
        raise ValueError(f"Unsupported UBM size {size}")
    depth, width = SIZES[size]
    revision = None
    if source == "random":
        encoder, config_hash, weights_hash = _random(size, seed)
    else:
        from universal_brain import load_encoder

        if source == "hub":
            path, revision = _hub(size)
        else:
            path = Path(source).expanduser().resolve()
            source = "local"
        config = (path / "config.json").read_bytes()
        if json.loads(config)["brain_model_config"]["encoder_dim"] != width:
            raise ValueError(f"Expected UBM {size} release")
        config_hash = hashlib.sha256(config).hexdigest()
        with (path / "model.safetensors").open("rb") as stream:
            weights_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        encoder = load_encoder(path, device="eeg", progress=False)
    encoder.requires_grad_(False).eval()
    if len(encoder.model.encoder.layers) != depth or encoder.model.config.encoder_dim != width:
        raise ValueError(f"Unexpected UBM {size} architecture")
    status = dict(size=size, source=source, seed=seed if source == "random" else None,
                  revision=revision, config_sha256=config_hash, weights_sha256=weights_hash,
                  depth=depth, width=width, features=28*width,
                  encoder_parameters=sum(p.numel() for p in encoder.model.encoder.parameters()))
    return encoder, status


@torch.inference_mode()
def extract(encoder, x, info, batch_size=16):
    """Block 3 residual stream, concatenating all EEG tokens without registers."""
    if x.ndim != 3 or x.shape[1:] != (14, 200) or not len(x) or batch_size < 1:
        raise ValueError("Expected N × 14 × 200 windows and positive batch size")
    encoder.eval()
    positions = _positions(info).to(next(encoder.parameters()).device)
    depth = len(encoder.model.encoder.layers)
    width = encoder.model.config.encoder_dim
    result = np.empty((len(x), 28*width), dtype=np.float32)
    for start in range(0, len(x), batch_size):
        batch = x[start:start+batch_size]
        tokens = _forward(encoder, batch, positions, depth=depth, width=width, blocks=(3,))[3]
        if not torch.isfinite(tokens).all():
            raise ValueError("Nonfinite UBM block 3 tokens")
        result[start:start+len(batch)] = tokens.flatten(1).cpu().numpy()
    return result
