"""Optional EEG estimators with no knowledge of the target labels or visit schedule.

Inputs are 1 s trial arrays in microvolts, shape (trials, channels, 200).
The caller owns the split and computes all metrics from the returned predictions.
"""

import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

SEEDS = (42, 43, 44)
SUPERVISED = {"eegnex": "EEGNeX", "conformer": "EEGConformer"}
EPOCHS = 12


def _weights(local):
    """Use the first resolved immutable revision, then reuse the local snapshot."""
    if local is not None:
        return local / "model.safetensors"
    from huggingface_hub import hf_hub_download

    options = {
        "repo_id": "braindecode/cbramod-pretrained",
        "filename": "model.safetensors",
    }
    try:
        return Path(hf_hub_download(**options, local_files_only=True))
    except OSError:
        return Path(hf_hub_download(**options))


def cbramod(local=None):
    """Load one frozen encoder and three matched random initializations."""
    import torch
    from braindecode.models import CBraMod
    from safetensors.torch import load_file

    path = _weights(local)
    state = load_file(str(path))

    def create(seed):
        torch.manual_seed(seed)
        return (
            CBraMod(n_chans=14, n_outputs=2, n_times=200, sfreq=200)
            .eval()
            .requires_grad_(False)
        )

    model = create(42)
    # A release head can differ across montages. Every encoder tensor is required.
    body = {k: v for k, v in state.items() if not k.startswith("final_layer.")}
    missing, extra = model.load_state_dict(body, strict=False)
    if extra or any(not k.startswith("final_layer.") for k in missing):
        raise ValueError("Incompatible CBraMod release")
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = dict(
        cbramod_sha256=checksum,
        cbramod_source="local" if local else "braindecode/cbramod-pretrained",
        cbramod_parameters=sum(
            p.numel()
            for k, p in model.named_parameters()
            if not k.startswith(("proj_out.", "final_layer."))
        ),
    )
    return [model, *[create(seed) for seed in SEEDS]], metadata


def predict(name, train, labels, test, seed):
    """Fit on the supplied training pool and return test predictions and cost."""
    import torch
    from braindecode import models

    torch.manual_seed(seed)
    x = torch.as_tensor(train, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.long)
    t = torch.as_tensor(test, dtype=torch.float32)
    if (
        x.ndim != 3
        or x.shape[-1] != 200
        or t.shape[1:] != x.shape[1:]
        or len(y) != len(x)
        or set(y.tolist()) != {0, 1}
    ):
        raise ValueError("Check shape and binary training labels")
    # Channel statistics are fit once on the training pool.
    center = x.mean((0, 2), keepdim=True)
    scale = x.std((0, 2), keepdim=True).clamp_min(1e-6)
    x, t = (x - center) / scale, (t - center) / scale
    start = perf_counter()
    model = getattr(models, SUPERVISED[name])(
        n_outputs=2, n_chans=x.shape[1], n_times=200, sfreq=200
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    model.train()
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(x)).chunk((len(x) + 31) // 32):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x[idx]), y[idx])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            optimizer.step()
    fitted = perf_counter()
    with torch.inference_mode():
        logits = model.eval()(t)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite output")
        pred = logits.argmax(1).numpy()
    elapsed = perf_counter() - fitted
    return pred, dict(
        parameters=sum(p.numel() for p in model.parameters()),
        train_n=len(y),
        fit_ms=1000 * (fitted - start),
        predict_us=1e6 * elapsed / len(t),
    )


def embed(model, epochs):
    """Flatten the single pre-head patch per channel and measure extraction time."""
    import torch

    start = perf_counter()
    with torch.inference_mode():
        t = torch.as_tensor(epochs, dtype=torch.float32) / 100
        x = (
            torch.cat([model(b, return_features=True)["features"] for b in t.split(32)])
            .flatten(1)
            .numpy()
        )
    ms = 1000 * (perf_counter() - start) / len(t)
    if x.shape != (len(t), 200 * t.shape[1]) or not np.isfinite(x).all():
        raise ValueError("Invalid CBraMod tokens")
    return x, ms
