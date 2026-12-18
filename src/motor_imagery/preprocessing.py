"""Transformações por tentativa. Nenhuma seleção depende de outros registros."""

from dataclasses import dataclass, replace

import mne
import numpy as np
from scipy import signal

from .datasets.core import Trial, validated


@dataclass(frozen=True)
class Preprocessing:
    window_s: tuple[float, float] = (0.5, 2.0)
    channels: tuple[str, ...] | None = None
    bad_channels: str = "reject"
    average_reference: bool = False
    baseline_s: tuple[float, float] | None = None
    bandpass_hz: tuple[float, float] | None = None
    notch_hz: tuple[float, ...] = ()
    sampling_hz: float | None = None
    reject_uv: float | None = None

    def __post_init__(self):
        if self.window_s is None or not isinstance(self.average_reference, bool):
            raise ValueError("Expected window_s and boolean average_reference")
        for interval in (self.window_s, self.baseline_s, self.bandpass_hz):
            if interval is not None and (
                len(interval) != 2 or not np.isfinite(interval).all() or interval[0] >= interval[1]
            ):
                raise ValueError("Invalid interval")
        if self.bad_channels not in ("reject", "drop", "interpolate"):
            raise ValueError("Invalid bad-channel policy")
        if self.channels is not None and (
            not self.channels or len(self.channels) != len(set(self.channels))
            or isinstance(self.channels, str)
        ):
            raise ValueError("Expected distinct channel names")
        for value in (self.sampling_hz, self.reject_uv, *self.notch_hz):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError("Expected a positive value")


def _samples(trial, bounds, limit):
    """Semi-open window, rounded to the closest native samples."""
    start, stop = np.rint((np.asarray(bounds) - trial.tmin) * trial.info["sfreq"]).astype(int)
    if start < 0 or stop > limit or stop <= start:
        return None
    return trial.data[:, start:stop]


def prepare(trial: Trial, config: Preprocessing) -> Trial:
    """Recorta antes de filtrar. Preserva a tentativa de origem sem mutação."""
    trial.validate()
    if trial.exclusions:
        return trial
    if "source_sfreq" in trial.metadata:
        raise ValueError("Trial already processed")
    if trial.time_origin == "unknown":
        raise ValueError("Confirm time_origin before segmentation")

    def exclude(reason):
        return replace(trial, data=None, exclusions=(reason,))

    fs = trial.info["sfreq"]
    limit = trial.data.shape[1]
    if trial.dataset == "stieger":
        # Limite exclusivo na grade nativa, antes de filtrar ou reamostrar.
        result = trial.metadata.get("resultind")
        duration = trial.metadata.get("triallength")
        if result is not None:
            if not isinstance(result, (float, int)) or not np.isfinite(result) or not float(result).is_integer():
                return exclude("invalid_result_index")
            limit = int(result) - 1
            zero = round(-trial.tmin * fs)
            if not zero <= limit < trial.data.shape[1]:
                return exclude("invalid_result_index")
            if duration is not None:
                # A pista precede o controle por 2 s no protocolo LR.
                offset = 2 if trial.time_origin == "target" else 0
                expected = zero + round((offset + duration) * fs)
                if abs(expected - limit) > 1:
                    return exclude("inconsistent_time_origin")
        elif trial.time_origin == "feedback" and duration is not None:
            limit = min(limit, round((duration - trial.tmin) * fs))
        else:
            return exclude("missing_result_index")

    x = _samples(trial, config.window_s, limit)
    if x is None:
        return exclude("short_trial")
    if config.baseline_s is not None:
        baseline = _samples(trial, config.baseline_s, limit)
        if baseline is None:
            return exclude("missing_baseline")
        x = x - baseline.mean(axis=1, keepdims=True)

    target = config.sampling_hz or fs
    requested = config.channels or trial.info.ch_names
    if set(requested) - set(trial.info.ch_names):
        return exclude("missing_channel")
    raw = mne.io.RawArray(x.astype(float, copy=True), trial.info.copy(), verbose=False)
    bads = set(raw.info["bads"]).intersection(requested)
    interpolated = []
    if bads:
        if config.bad_channels == "interpolate":
            if len(raw.ch_names) == len(raw.info["bads"]):
                return exclude("all_channels_bad")
            positions = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
            if not np.isfinite(positions).all() or np.any(np.linalg.norm(positions, axis=1) == 0):
                return exclude("missing_channel_positions")
            raw.interpolate_bads(reset_bads=True, verbose=False)
            interpolated = sorted(bads)
        elif config.bad_channels == "reject" or config.channels is not None:
            return exclude("bad_channel")
        elif len(bads) == len(requested):
            return exclude("all_channels_bad")
        else:
            requested = [name for name in requested if name not in bads]
    raw.pick(list(requested))
    if config.average_reference:
        if len(raw.ch_names) < 2:
            raise ValueError("Average reference requires multiple channels")
        raw.set_eeg_reference("average", verbose=False)
    x = raw.get_data()
    if config.reject_uv and np.ptp(x, axis=1).max() * 1e6 > config.reject_uv:
        return exclude("peak_to_peak")

    if (config.notch_hz or config.bandpass_hz) and x.shape[1] <= 27:
        return exclude("too_short_for_filter")
    for frequency in config.notch_hz:
        if frequency >= fs / 2:
            raise ValueError("Notch exceeds Nyquist frequency")
        b, a = signal.iirnotch(frequency, Q=30, fs=fs)
        raw.apply_function(lambda samples: signal.filtfilt(b, a, samples), verbose=False)
    if config.bandpass_hz:
        low, high = config.bandpass_hz
        if not 0 < low < high < min(fs, target) / 2:
            raise ValueError("Bandpass outside valid frequency range")
        raw.filter(low, high, method="iir", iir_params=dict(order=4, ftype="butter"),
                   phase="zero", verbose=False)
    if target != fs:
        raw.resample(target, method="polyphase", verbose=False)
    start = trial.tmin + round((config.window_s[0] - trial.tmin) * fs) / fs
    result = replace(trial, data=raw.get_data(), info=raw.info, tmin=start,
                     metadata={**trial.metadata, "source_sfreq": fs,
                               "source_bads": list(trial.info["bads"]),
                               "interpolated_channels": interpolated})
    result.validate()
    return result


def sliding_windows(trial: Trial, length_s=1.0, stride_s=0.2):
    """Janelas completas de uma tentativa já segmentada, sempre com a mesma chave."""
    trial.validate()
    if trial.exclusions:
        return
    if trial.time_origin == "unknown":
        raise ValueError("Confirm time_origin before segmentation")
    fs = trial.info["sfreq"]
    width, step = round(length_s * fs), round(stride_s * fs)
    if min(width, step) < 1:
        raise ValueError("Window and stride must contain at least one sample")
    for start in range(0, trial.data.shape[1] - width + 1, step):
        yield replace(trial, tmin=trial.tmin + start / fs,
                      data=trial.data[:, start:start + width].copy())


def fit_normalizer(train, method="standard"):
    """Estima estatísticas por canal só no treino. Retorna uma função para arrays."""
    from sklearn.preprocessing import StandardScaler

    if method not in ("standard", "robust"):
        raise ValueError("Expected standard or robust")
    scaler = StandardScaler()
    samples = []
    channels = None
    for trial in validated(train):
        if trial.exclusions:
            continue
        if channels is None:
            channels = tuple(trial.info.ch_names)
        if tuple(trial.info.ch_names) != channels:
            raise ValueError("Inconsistent training montage")
        if method == "standard":
            scaler.partial_fit(trial.data.T)
        else:
            samples.append(trial.data)
    if channels is None:
        raise ValueError("No training data")
    if method == "robust":
        q1, median, q3 = np.percentile(np.concatenate(samples, axis=1), [25, 50, 75], axis=1)
        if np.any(q3 <= q1):
            raise ValueError("Zero training IQR")

    def transform(trial):
        trial.validate()
        if trial.exclusions or tuple(trial.info.ch_names) != channels:
            raise ValueError("Excluded trial or incompatible montage")
        if method == "standard":
            return scaler.transform(trial.data.T).T
        return (trial.data - median[:, None]) / (q3 - q1)[:, None]

    return transform
