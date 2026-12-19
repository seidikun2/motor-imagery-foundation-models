"""Janelas WAP independentes. Nenhum filtro acessa amostras de outra janela."""

from collections import defaultdict
from dataclasses import replace
from functools import partial

import mne
import numpy as np
from scipy import signal

from .datasets.core import validated
from .datasets.wap import WAP_CHANNELS, read_wap
from .pilot import CHANNELS

WINDOWS = {
    "pre": (-1, 0), "onset": (0, 1), "early_cue": (0.25, 1.25),
    "mixed": (0.5, 2), "late": (1, 3), "extended": (2, 4),
}
BANDS = ("5-35", "8-30", "0.1-75")
REFERENCES = ("original", "average")
_PICKS = [WAP_CHANNELS.index(name) for name in CHANNELS]


def load_windows(master, person, task, number, windows=None):
    """Lê uma vez por janela para preservar exclusões específicas do intervalo."""
    names = tuple(WINDOWS if windows is None else windows)
    if not set(names).issubset(WINDOWS) or len(set(names)) != len(names):
        raise ValueError("Expected distinct WAP window names")
    return {
        name: list(read_wap(master, person, [number], condition=task, interval=WINDOWS[name]))
        for name in names
    }


def _quality(t, start, stop, high):
    if t.exclusions:
        return t.exclusions, ()
    if "source_sfreq" in t.metadata:
        raise ValueError("Expected unprocessed WAP trials")
    if tuple(t.info.ch_names) != WAP_CHANNELS:
        return ("unexpected_montage",), ()
    fs = t.info["sfreq"]
    if high >= fs / 2:
        return ("insufficient_sampling_rate",), ()
    if round(t.tmin * fs) != round(start * fs) or (
        t.data.shape[1] != round(stop * fs) - round(start * fs)
    ):
        raise ValueError("Trial does not match the requested WAP window")
    # Detectar constantes no trecho original, antes de qualquer filtro IIR.
    flat = np.ptp(t.data[_PICKS], axis=1) == 0
    bads = tuple(c for c, fixed in zip(CHANNELS, flat) if fixed or c in t.info["bads"])
    if len(bads) > 2:
        return ("too_many_bad_channels",), ()
    if bads:
        xyz = np.array([t.info["chs"][i]["loc"][:3] for i in _PICKS])
        if not np.isfinite(xyz).all() or np.any(np.linalg.norm(xyz, axis=1) == 0):
            return ("missing_channel_positions",), ()
    return (), tuple(sorted(bads))


def _batch(group, bads, limits, reference, samples):
    """Mesmo registro e sensores ruins. O eixo temporal de cada época é isolado."""
    first = group[0]
    info = mne.pick_info(first.info, _PICKS)
    info["bads"] = list(bads)
    data = np.stack([t.data[_PICKS] for t in group])
    epochs = mne.EpochsArray(data, info, proj=False, verbose=False)
    if bads:
        epochs.interpolate_bads(reset_bads=True, verbose=False)
    if reference == "average":
        epochs.set_eeg_reference("average", verbose=False)
    if limits == (0.1, 75):
        for frequency in (50, 60):
            b, a = signal.iirnotch(frequency, Q=30, fs=info["sfreq"])
            epochs.apply_function(partial(signal.filtfilt, b, a), channel_wise=False)
    epochs.filter(*limits, method="iir", iir_params=dict(order=4, ftype="butter"),
                  phase="zero", verbose=False)
    if info["sfreq"] != 200:
        epochs.resample(200, method="polyphase", verbose=False)
    x = epochs.get_data(copy=False)
    if x.shape != (len(group), 14, samples) or epochs.info["sfreq"] != 200:
        raise ValueError("Unexpected WAP output grid")
    for t, eeg in zip(group, x, strict=True):
        metadata = dict(t.metadata, source_sfreq=t.info["sfreq"],
                        source_bads=list(bads), interpolated_channels=list(bads))
        result = replace(t, info=epochs.info.copy(), data=eeg, metadata=metadata)
        result.validate()
        yield result


def transform(records, window, band, reference):
    """Retorna tentativas incluídas e auditoria na ordem de entrada.

    feedback_overlap indica exposição potencial após o início 781. Não há
    inferência de fim do feedback. Sem marcador, a exposição é desconhecida.
    """
    if window not in WINDOWS:
        raise ValueError("Unknown window")
    return transform_interval(records, WINDOWS[window], band, reference)


def transform_interval(records, interval, band, reference):
    """Apply the same isolated-window pipeline to cue- or marker-aligned data."""
    if band not in BANDS or reference not in REFERENCES:
        raise ValueError("Unknown band or reference")
    if not records:
        return [], []
    start, stop = interval
    limits = tuple(map(float, band.split("-")))
    ledger, batches = [], defaultdict(list)
    for t in validated(records):
        reasons, bads = _quality(t, start, stop, limits[1])
        delay = t.metadata.get("next_781_s")
        if delay is not None:
            delay = float(delay)
        marker = 0.0 if delay is not None and t.time_origin == "781" else delay
        ledger.append(dict(
            key=t.key, label=t.label, exclusions=list(reasons), interpolated=list(bads),
            next_781_s=delay, feedback_overlap=None if marker is None else marker < stop,
            marker_in_window=None if marker is None else start <= marker < stop,
        ))
        if not reasons:
            batches[t.key[:-1], bads].append(t)
    ready = {}
    for (_, bads), group in batches.items():
        for trial in _batch(group, bads, limits, reference, round((stop - start) * 200)):
            ready[trial.key] = trial
    return [ready[row["key"]] for row in ledger if not row["exclusions"]], ledger
