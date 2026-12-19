"""Inspeção local de cabeçalhos e anotações GDF sem carregar amostras de EEG."""

import math
import re
from collections import Counter
from pathlib import Path

import mne

from .wap import _cue


def _event_counts(descriptions):
    """Preserve numeric markers only, excluding MNE BAD/EDGE annotations."""
    counts = Counter()
    for description in descriptions:
        if description.casefold().startswith(("bad", "edge")):
            continue
        code = _cue(description)
        if code is None:
            marker = re.fullmatch(r"(?:Stim/)?([0-9]+)", description.strip(), re.IGNORECASE)
            if marker is None:
                continue
            code = int(marker[1])
        counts[str(code)] += 1
    return counts


def inspect_gdf(path: Path) -> dict:
    """Summarize EEG channels and numeric annotations, without paths or free text.

    The ISO calendar date comes from MNE meas_date, without guessing a local
    timezone. Counts refer to annotated cues before any trial rejection.
    """
    with mne.io.read_raw_gdf(path, preload=False, verbose=False) as raw:
        info = raw.info
        date = info["meas_date"]
        sfreq = float(info["sfreq"])
        if not math.isfinite(sfreq) or sfreq <= 0:
            raise ValueError("Invalid sampling frequency")
        picks = mne.pick_types(info, meg=False, eeg=True, exclude=[])
        channels = [info["ch_names"][i] for i in picks]
        events = _event_counts(raw.annotations.description)
        return {
            "date": date.date().isoformat() if date is not None else "",
            "sfreq": sfreq,
            "n_eeg": len(channels),
            "channels": channels,
            "bads": [name for name in info["bads"] if name in channels],
            "left": events["769"],
            "right": events["770"],
            "events": dict(events),
            "duration_s": raw.n_times / sfreq,
        }
