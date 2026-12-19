"""Representações congeladas do UBM Tiny com NeuralTrain 0.5.

Tokenizer.patchify preserva os eixos espaço e tempo. PretrainedModule._run_encoder
anexa registros ao fim de cada sequência. O Transformer Titan compacta os
tokens válidos dos exemplos do lote antes dos blocos. Aqui exigimos janelas
completas sem padding, separamos os exemplos e descartamos os registros.
L03 e L06 são saídas residuais dos blocos. L12 inclui a normalização final
da interface oficial. O resumo channel faz a média no tempo por eletrodo.
"""

from contextlib import ExitStack

import numpy as np
import torch

from .tiny import _positions


def _forward(encoder, batch, positions, *, depth=12, width=192, blocks=(3, 6)):
    """Capture requested intermediate layers in one pass, including internal sub-batches."""
    if not np.isfinite(batch).all():
        raise ValueError("Nonfinite EEG")
    low, center, high = np.percentile(batch, [25, 50, 75], axis=-1, keepdims=True)
    if np.any(high <= low):
        raise ValueError("Zero channel IQR")
    scaled = np.clip((batch - center) / (high - low), -20, 20)
    layers = list(encoder.model.encoder.layers.values())
    if len(layers) != depth or encoder.time_patch_size != 100 or encoder.spatial_patch_size != 1:
        raise ValueError("Unexpected UBM depth or EEG patch shape")
    captured = {index: [] for index in blocks}
    with ExitStack() as stack:
        for index, parts in captured.items():
            handle = layers[index - 1].register_forward_hook(
                lambda module, inputs, output, parts=parts: parts.append(output.clone())
            )
            stack.callback(handle.remove)
        final = encoder(
            x=torch.as_tensor(scaled, dtype=torch.float32, device=positions.device),
            channel_positions=positions.repeat(len(batch), 1, 1),
        )
    n_tokens = 14 * (batch.shape[2] // 100)
    n_packed = n_tokens + encoder.model.config.n_register_tokens
    outputs = {}
    for index, parts in captured.items():
        packed = torch.cat(parts, dim=1)
        if packed.shape != (1, len(batch) * n_packed, width):
            raise ValueError("Incomplete or unexpected UBM packed tokens")
        outputs[index] = packed.reshape(len(batch), n_packed, width)[:, :n_tokens]
    if final.shape != (len(batch), n_tokens, width):
        raise ValueError("Unexpected UBM final token layout")
    outputs[depth] = final
    return outputs


@torch.inference_mode()
def extract(encoder, x, info, batch_size=16):
    """Return nine 2-D feature arrays in window order, without fitting statistics."""
    if (x.ndim != 3 or x.shape[1] != 14 or x.shape[2] not in (200, 300, 400)
            or not len(x) or batch_size < 1):
        raise ValueError("Expected N × 14 × (200, 300 or 400) and positive batch size")
    encoder.eval()
    positions = _positions(info).to(next(encoder.parameters()).device)
    result = {}
    for start in range(0, len(x), batch_size):
        batch = x[start:start + batch_size]
        for layer, tokens in _forward(encoder, batch, positions).items():
            if not torch.isfinite(tokens).all():
                raise ValueError("Nonfinite Tiny tokens")
            channels = tokens.reshape(len(batch), 14, -1, 192).mean(dim=2)
            for name, values in (("global", tokens.mean(dim=1)),
                                 ("channel", channels.flatten(1)),
                                 ("flat", tokens.flatten(1))):
                key = f"L{layer:02d}-{name}"
                if key not in result:
                    result[key] = np.empty((len(x), values.shape[1]), dtype=np.float32)
                result[key][start:start + len(batch)] = values.cpu().numpy()
    return result
