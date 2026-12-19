"""Test GDF inspection against MNE objects with synthetic metadata."""

import json
from datetime import UTC, datetime
from unittest.mock import Mock

import mne
import numpy as np
import pytest

from motor_imagery.datasets.gdf import inspect_gdf


@pytest.fixture
def recording(monkeypatch):
    info = mne.create_info(["C3", "C4", "EOG"], 200, ["eeg", "eeg", "eog"])
    info["bads"] = ["C3", "EOG"]
    info["subject_info"] = {"first_name": "Private"}
    raw = mne.io.RawArray(np.zeros((3, 500)), info, verbose=False)
    reader = Mock(return_value=raw)
    monkeypatch.setattr(mne.io, "read_raw_gdf", reader)
    monkeypatch.setattr(raw, "get_data", Mock(side_effect=AssertionError("unexpected EEG read")))
    monkeypatch.setattr(raw, "close", Mock(wraps=raw.close))
    return raw, reader


def test_lazy_numeric_inspection(recording, tmp_path):
    raw, reader = recording
    raw.set_meas_date(datetime(2025, 6, 8, 23, 45, tzinfo=UTC))
    descriptions = ["769", "Stim/769", "770", "1769", "Stim/768", "BAD 770",
                    "edge/769", "Private note 42", "768"]
    raw.set_annotations(mne.Annotations(np.arange(len(descriptions)) / 5, 0, descriptions))
    path = tmp_path / "Private.gdf"
    result = inspect_gdf(path)
    reader.assert_called_once_with(path, preload=False, verbose=False)
    raw.close.assert_called_once()
    assert result == {
        "date": "2025-06-08",
        "sfreq": 200.0,
        "duration_s": 2.5,
        "channels": ["C3", "C4"],
        "n_eeg": 2,
        "bads": ["C3"],
        "left": 2,
        "right": 1,
        "events": {"769": 2, "770": 1, "1769": 1, "768": 2},
    }
    assert "Private" not in json.dumps(result, allow_nan=False)


def test_no_annotations_or_date(recording, tmp_path):
    result = inspect_gdf(tmp_path / "unknown.gdf")
    assert result["date"] == ""
    assert result["events"] == {}
    assert result["left"] == result["right"] == 0
