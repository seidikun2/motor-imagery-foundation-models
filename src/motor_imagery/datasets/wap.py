"""Read WAP recordings selected through a local recording index."""

import csv
import re
from datetime import datetime
from pathlib import Path

import mne
import numpy as np

from .core import Trial


WAP_CHANNELS = tuple("FC1 FCz FC2 FCP1h FCP2h C3 C1 Cz C2 C4 CCP1h CCP2h CP1 CPz CP2 Pz".split())
_GENERIC = tuple(f"Channel {n}" for n in range(1, 17))


def canonical_condition(name):
    return "BarTrn1" if name == "BarTr1" else name


def protocol(name):
    if re.fullmatch(r"BarTrn[1-9]\d*", name):
        return {"control": "closed_loop_bars", "classifier_training_family": "Trn"}
    if re.fullmatch(r"Trn[1-9]\d*", name):
        return {"control": "open_loop"}
    return {"control": "unknown"}


def _apply_template(raw, metadata):
    """Only infer labels for the exact generic GDF sequence in acquisition order."""
    picks = mne.pick_types(raw.info, meg=False, eeg=True, exclude=[])
    names = tuple(raw.ch_names[i] for i in picks)
    metadata.update(original_channels=names, channel_source="header")
    if names == _GENERIC:
        raw.rename_channels(dict(zip(names, WAP_CHANNELS)))
        metadata["channel_source"] = "assumed_wap_template"
    elif names != WAP_CHANNELS:
        return
    # FCP1h/FCP2h are absent from this atlas. Never silently substitute FCC.
    raw.set_montage("colin27_1005", on_missing="ignore", verbose=False)
    metadata["montage"] = "colin27_1005"
    metadata["unpositioned_channels"] = [
        raw.ch_names[i] for i in picks if not np.isfinite(raw.info["chs"][i]["loc"][:3]).all()
    ]


def _session_rows(master, conditions=None, subject=None):
    """Rank unique calendar days before selecting sessions or reading files."""
    groups = {}
    if conditions is not None:
        conditions = {canonical_condition(c) for c in conditions}
    with master.open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream)
        required = {"subject", "type", "full_date", "recording_id"}
        if not required.issubset(table.fieldnames or ()):
            raise ValueError("missing WAP master columns")
        for row in table:
            person, condition = row["subject"], canonical_condition(row["type"])
            if subject is not None and person != subject:
                continue
            if conditions is not None and condition not in conditions:
                continue
            if not (person or "").strip() or not (condition or "").strip():
                raise ValueError(f"missing WAP subject or type at line {table.line_num}")
            try:
                day = datetime.fromisoformat(row["full_date"] or "").date()
            except ValueError:
                raise ValueError(f"invalid WAP full_date at line {table.line_num}") from None
            days = groups.setdefault((person, condition), {})
            days.setdefault(day, []).append((table.line_num, row))

    for person, condition in sorted(groups):
        days = groups[person, condition]
        for session, day in enumerate(sorted(days), 1):
            yield (person, condition, session), days[day]


def _checked_runs(master, rows, files, *, allow_missing=False):
    """Track physical files across calls, but recording IDs only within a session."""
    runs, records = set(), []
    for line, row in rows:
        run = (row["recording_id"] or "").strip()
        if not run or run in runs:
            raise ValueError(f"missing or duplicate recording_id within session at line {line}")
        runs.add(run)
        for column in ("final_repaired_file", "repaired_file", "gdf_file"):
            value = (row.get(column) or "").strip()
            if value:
                break
        else:
            if allow_missing:
                continue
            raise ValueError(f"missing WAP recording path at line {line}")
        try:
            path = (master.parent / Path(value).expanduser()).resolve(strict=True)
            stat = path.stat()
        except FileNotFoundError:
            if allow_missing:
                continue
            raise FileNotFoundError(f"missing WAP recording file at line {line}") from None
        key = (stat.st_dev, stat.st_ino)
        if key in files:
            raise ValueError(f"duplicate WAP recording file at lines {files[key]} and {line}")
        files[key] = line
        metadata = {
            "session_nb": row.get("session_nb") or None,
            "full_date": row["full_date"],
            "recording_id": run,
            "source_column": column,
            "original_condition": row.get("original_condition") or row["type"],
            **protocol(canonical_condition(row["type"])),
        }
        records.append((path, metadata))
    return records


def wap_inventory(master, conditions=None) -> list[tuple[str, str, int]]:
    """List subject, condition and chronological session keys without loading EEG.

    Missing paths/files remain scheduled for session-level errors in read_wap.
    Reject a physical file used twice anywhere in the selected inventory,
    including links. Errors identify CSV lines without exposing private paths.
    """
    master = Path(master).expanduser()
    if isinstance(conditions, str):
        raise TypeError("conditions must be a sequence of WAP condition names")
    keys, files = [], {}
    for key, rows in _session_rows(master, conditions):
        _checked_runs(master, rows, files, allow_missing=True)
        keys.append(key)
    return keys


def _recordings(master, subject, condition, sessions):
    requested = list(sessions)
    if not requested or any(type(s) is not int or s < 1 for s in requested):
        raise ValueError("sessions must contain positive integers")
    if len(set(requested)) != len(requested):
        raise ValueError("duplicate session")
    groups = dict(_session_rows(master, [condition], subject))
    if max(requested) > len(groups):
        raise ValueError("no WAP recordings for requested subject, condition or session")

    files, recordings = {}, []
    for session in sorted(requested):
        rows = groups[subject, condition, session]
        for path, metadata in _checked_runs(master, rows, files):
            recordings.append((session, path, metadata))
    return recordings


def _open(path):
    if path.name.lower().endswith((".fif", ".fif.gz")):
        return mne.io.read_raw_fif(path, preload=False, verbose=False)
    if path.suffix.lower() == ".gdf":
        return mne.io.read_raw_gdf(path, preload=False, verbose=False)
    raise ValueError("expected FIF or GDF recording")


def _cue(description):
    match = re.search(r"(?<!\d)(769|770)\s*$", description)
    return int(match[1]) if match else None


def _timing(raw, samples):
    """Match 781 locally in sample coordinates, without borrowing from another trial."""
    ends = set(samples)
    markers = []
    for annotation in raw.annotations:
        desc = annotation["description"]
        sample = round((annotation["onset"] - raw.first_time) * raw.info["sfreq"])
        if re.search(r"(?<!\d)781\s*$", desc):
            markers.append(sample)
        elif re.search(r"(?<!\d)(768|800)\s*$", desc) or desc.casefold() == "bad boundary":
            ends.add(sample)
    ends = np.array(sorted(ends))
    markers = np.array(sorted(markers))
    for sample in samples:
        index = ends.searchsorted(sample, side="right")
        limit = int(ends[index]) if index < len(ends) else raw.n_times
        local = markers[markers.searchsorted(sample, side="right"):markers.searchsorted(limit)]
        shift = int(local[0] - sample) if len(local) == 1 else None
        yield shift, limit, len(local)


def _segments(raw, interval):
    for segment in _read_segments(raw, interval, None):
        yield segment[:-1]


def _read_segments(raw, interval, anchor):
    fs = float(raw.info["sfreq"])
    start_s, stop_s = interval
    if not np.isfinite(interval).all() or stop_s <= start_s:
        raise ValueError("invalid WAP interval")
    left, right = round(start_s * fs), round(stop_s * fs)
    if left >= right:
        raise ValueError("empty WAP interval")
    picks = mne.pick_types(raw.info, meg=False, eeg=True, exclude=[])
    if not len(picks):
        raise ValueError("no EEG channels")
    info = mne.pick_info(raw.info, picks)
    names = {name.strip().casefold() for name in info.ch_names}
    if "" in names or len(names) != len(picks):
        raise ValueError("empty or duplicate EEG channels")
    if not set(info.ch_names).difference(info["bads"]):
        raise ValueError("all EEG channels marked bad")
    events, _ = mne.events_from_annotations(raw, event_id=_cue, verbose=False)
    if not len(events):
        raise ValueError("no WAP cues 769/770")
    samples = events[:, 0] - raw.first_samp
    if np.any(np.diff(samples) <= 0):
        raise ValueError("duplicate or unordered WAP cues")

    # BAD annotations include zero-duration cuts such as MNE's BAD boundary.
    bad = []
    for annotation in raw.annotations:
        if annotation["description"].casefold().startswith("bad"):
            onset = annotation["onset"] - raw.first_time
            bad.append((round(onset * fs), round((onset + annotation["duration"]) * fs)))

    timing = _timing(raw, samples) if anchor else None
    last_stop = 0
    for i, sample in enumerate(samples):
        origin = int(sample)
        reasons = []
        delay = None
        if timing is not None:
            shift, limit, count = next(timing)
            if shift is not None:
                delay = shift / fs
                if anchor == "781":
                    origin += shift
            elif anchor == "781":
                reasons.append("ambiguous_781" if count else "missing_781")
            if origin + right > limit and limit < raw.n_times:
                reasons.append("trial_boundary")
        start, stop = origin + left, origin + right
        if start < 0 or stop > raw.n_times:
            reasons.append("incomplete")
        if i + 1 < len(samples) and stop > samples[i + 1]:
            reasons.append("next_cue")
        if i and start <= samples[i - 1]:
            reasons.append("previous_cue")
        if 0 <= start < last_stop:
            reasons.append("overlap")
        if any(a < stop and b > start for a, b in bad):
            reasons.append("bad_annotation")
        data = None
        if not reasons:
            data = raw.get_data(picks=picks, start=start, stop=stop)
            if not np.isfinite(data).all():
                reasons.append("nonfinite")
                data = None
            else:
                last_stop = stop
        yield int(events[i, 0]), int(events[i, 2]), info, left / fs, data, tuple(reasons), delay


def read_wap(master, subject, sessions, *, condition="Trn1", interval=(-0.5, 2.0), anchor=None):
    """Yield WAP trials in date order, including exclusions with data=None.

    Sessions are 1-based ranks of unique ISO calendar dates per subject and
    condition. The run is recording_id and trial is the absolute MNE sample
    of the 769/770 annotation. The interval in seconds is half-open, rounded
    to samples. Generic WAP GDF labels use the protocol template.
    Original labels remain in metadata. No filters, rereferencing or repairs are applied.

    Metadata retains literal session_nb (if available), full_date, recording_id,
    source_column, source_format, event_sample and header frequencies in Hz.
    No acquisition rate prior to any repair is inferred from processed files.
    Explicit anchors "cue" and "781" respect trial boundaries. The latter
    requires a unique 781 strictly after the cue, with tmin relative to 781.
    In both modes next_781_s is measured from the cue, which remains the key.
    """
    if anchor not in (None, "cue", "781"):
        raise ValueError("Invalid trial anchor")
    master = Path(master).expanduser()
    condition = canonical_condition(condition)
    for session, path, metadata in _recordings(master, str(subject), condition, sessions):
        with _open(path) as raw:
            metadata.update(
                source_format="gdf" if path.suffix.lower() == ".gdf" else "fif",
                sfreq_hz=float(raw.info["sfreq"]),
                highpass_hz=raw.info["highpass"],
                lowpass_hz=raw.info["lowpass"],
            )
            if metadata["source_format"] == "gdf":
                _apply_template(raw, metadata)
            if anchor is None:
                markers = np.array([a["onset"] - raw.first_time for a in raw.annotations
                                    if a["description"] == "781"])
            for sample, code, info, tmin, data, reasons, delay in _read_segments(raw, interval, anchor):
                if anchor is None:
                    cue = (sample - raw.first_samp) / raw.info["sfreq"]
                    index = np.searchsorted(markers, cue)
                    delay = float(markers[index] - cue) if index < len(markers) else None
                yield Trial(
                    dataset="wap", subject=str(subject), session=session,
                    run=metadata["recording_id"], trial=sample,
                    condition=condition, event=code, label=int(code == 770),
                    data=data, info=info.copy(), tmin=tmin, time_origin=anchor or "annotation",
                    exclusions=reasons, metadata={**metadata, "event_sample": sample, "next_781_s": delay},
                )
