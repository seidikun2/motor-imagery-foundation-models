"""Synthetic WAP recordings only. No private master or files required."""

import csv
import json

import mne
import numpy as np
import pytest

from motor_imagery.datasets.core import validated
from motor_imagery.datasets.wap import read_wap, wap_inventory


def _fif(path, events=((1, "Stim/769"), (5, "770")), *, bads=("C4",), nan=False):
    info = mne.create_info(["C3", "C4", "EOG"], 200, ["eeg", "eeg", "eog"])
    data = np.arange(6000).reshape(3, 2000) * 1e-9
    if nan:
        data[0, 1000] = np.nan
    raw = mne.io.RawArray(data, info, first_samp=123, verbose=False)
    raw.set_montage("colin27_1020")
    raw.info["bads"] = list(bads)
    onsets, descriptions = zip(*events)
    raw.set_annotations(mne.Annotations(onsets, [0] * len(events), descriptions))
    raw.save(path, verbose=False)
    return data


def _master(folder, *rows, column="final_repaired_file"):
    path = folder / "final_master.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject", "type", "full_date", "session_nb", "recording_id", column])
        for row in rows:
            writer.writerow(["01", *row])
    return path


def test_chronological_sessions_and_unmodified_eeg(tmp_path):
    for name in ("early", "late", "repeat"):
        data = _fif(tmp_path / f"{name}_raw.fif")
    master = _master(
        tmp_path,
        ("Trn1", "2025-02-01", "01", "r2", "late_raw.fif"),
        ("BarTrn1", "2024-12-10", "10", "r3", "ignored_raw.fif"),
        ("Trn1", "2025-01-01T10:00", "01", "r1", "early_raw.fif"),
        ("Trn1", "2025-01-01T11:00", "01", "r4", "repeat_raw.fif"),
    )
    trials = list(validated(read_wap(master, "01", [2, 1])))
    assert [t.session for t in trials] == [1, 1, 1, 1, 2, 2]
    assert [t.run for t in trials] == ["r1", "r1", "r4", "r4", "r2", "r2"]
    assert [t.label for t in trials] == [0, 1] * 3
    first = trials[0]
    assert first.trial == 323 and first.event == 769
    assert first.metadata["session_nb"] == "01"
    assert first.metadata["full_date"] == "2025-01-01T10:00"
    json.dumps(first.metadata, allow_nan=False)
    assert first.info.ch_names == ["C3", "C4"]
    assert first.info["bads"] == ["C4"]
    assert np.isfinite(first.info["chs"][0]["loc"][:3]).all()
    assert first.tmin == -0.5
    np.testing.assert_allclose(first.data, data[:2, 100:600])
    trial = next(read_wap(master, "01", [2], interval=(0.5, 2)))
    assert trial.session == 2 and trial.data.shape == (2, 300)


def test_exclusions_and_half_open_boundaries(tmp_path):
    events = [
        (0.1, "769"), (1, "770"), (2, "769"), (3, "BAD boundary"),
        (4, "1769"), (5, "770"), (7.5, "769"), (9.5, "770"),
    ]
    _fif(tmp_path / "test_raw.fif", events, nan=True)
    master = _master(tmp_path, ("Trn1", "2024-01-01", "", "a", "test_raw.fif"),
                     column="repaired_file")
    trials = list(validated(read_wap(master, "01", [1])))
    assert len(trials) == 6
    assert "incomplete" in trials[0].exclusions
    assert "next_cue" in trials[1].exclusions
    assert "bad_annotation" in trials[2].exclusions
    assert "nonfinite" in trials[3].exclusions
    assert not trials[4].exclusions
    assert "incomplete" in trials[5].exclusions
    assert all((t.data is None) == bool(t.exclusions) for t in trials)


def test_overlap_and_bad_channels(tmp_path):
    _fif(tmp_path / "test_raw.fif", [(1, "769"), (3, "770")])
    master = _master(tmp_path, ("Trn1", "2024-01-01", "", "a", "test_raw.fif"))
    first, second = read_wap(master, "01", [1])
    assert not first.exclusions
    assert second.exclusions == ("overlap",)
    _fif(tmp_path / "bad_raw.fif", bads=("C3", "C4"))
    master = _master(tmp_path, ("Trn1", "2024-01-01", "", "a", "bad_raw.fif"))
    with pytest.raises(ValueError, match="all EEG channels"):
        list(read_wap(master, "01", [1]))


def test_invalid_master_selection_and_events(tmp_path):
    _fif(tmp_path / "test_raw.fif", [(1, "769"), (1, "770")])
    row = ("Trn1", "2024-01-01", "", "a", "test_raw.fif")
    master = _master(tmp_path, row)
    with pytest.raises(ValueError, match="duplicate or unordered"):
        list(read_wap(master, "01", [1]))
    for sessions in ([], [0], [1, 1], [1, 2]):
        with pytest.raises(ValueError):
            list(read_wap(master, "01", sessions))
    with pytest.raises(ValueError, match="no WAP recordings"):
        list(read_wap(master, "1", [1]))
    for duplicate in (row, (*row[:3], "b", "./test_raw.fif")):
        master = _master(tmp_path, row, duplicate)
        with pytest.raises(ValueError, match="duplicate"):
            list(read_wap(master, "01", [1]))


def test_wap_audit_cli(tmp_path):
    from motor_imagery.datasets.__main__ import main

    _fif(tmp_path / "test_raw.fif", bads=())
    master = _master(tmp_path, ("Trn1", "2024-01-01", "06", "run1", "test_raw.fif"))
    paths = tmp_path / "local.yaml"
    paths.write_text(f"wap_master: {master}\n")
    output = tmp_path / "audit"
    main(["wap", "--local", str(paths), "--subject", "01", "--sessions", "1",
          "--profile", "configs/conventional.yaml", "--output", str(output)])
    rows = [json.loads(line) for line in (output / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["samples"] == 300
    assert rows[0]["key"] == ["wap", "01", "Trn1", 1, "run1", 323]
    assert rows[0]["metadata"]["session_nb"] == "06"
    assert [r["label"] for r in rows] == [0, 1]


def test_inventory_uses_all_dates_including_unavailable_recordings(tmp_path):
    _fif(tmp_path / "later_raw.fif")
    master = _master(
        tmp_path,
        ("Trn1", "2024-03-01", "1", "a", "later_raw.fif"),
        ("BarTrn1", "2024-02-01", "1", "a", ""),
        ("Trn1", "2024-01-01T10:00", "1", "a", "absent_raw.fif"),
        ("Trn1", "2024-01-01T11:00", "1", "b", "also_absent_raw.fif"),
    )
    with master.open("a", newline="") as stream:
        csv.writer(stream).writerow(["10", "Other", "2024-01-01", "", "a", "other.gdf"])
    assert wap_inventory(master) == [
        ("01", "BarTrn1", 1), ("01", "Trn1", 1), ("01", "Trn1", 2), ("10", "Other", 1)
    ]
    assert wap_inventory(master, ["Trn1"]) == [("01", "Trn1", 1), ("01", "Trn1", 2)]
    assert wap_inventory(master, []) == []
    with pytest.raises(FileNotFoundError, match="line 4"):
        list(read_wap(master, "01", [1]))
    assert next(read_wap(master, "01", [2])).session == 2


@pytest.mark.parametrize(
    "person,condition,alias",
    [("01", "Trn1", "relative"), ("02", "Trn1", "hard"), ("01", "Other", "symbolic")],
)
def test_inventory_rejects_reused_files_across_groups(tmp_path, person, condition, alias):
    source = tmp_path / "recording_raw.fif"
    source.touch()
    other = tmp_path / "alias_raw.fif"
    if alias == "hard":
        other.hardlink_to(source)
    elif alias == "symbolic":
        other.symlink_to(source)
    else:
        other = "./recording_raw.fif"
    master = _master(tmp_path, ("Trn1", "2024-01-01", "", "a", source))
    with master.open("a", newline="") as stream:
        csv.writer(stream).writerow([person, condition, "2024-01-02", "", "a", other])
    with pytest.raises(ValueError, match=r"duplicate WAP recording file at lines (2 and 3|3 and 2)"):
        wap_inventory(master)
    if condition == "Other":
        assert wap_inventory(master, ["Trn1"]) == [("01", "Trn1", 1)]
