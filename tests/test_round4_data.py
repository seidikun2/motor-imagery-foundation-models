import json

import mne
import numpy as np
import pytest

from motor_imagery.datasets.wap import WAP_CHANNELS, read_wap
from motor_imagery.round4_data import WINDOWS, session


def _record(tmp_path, events):
    info = mne.create_info(WAP_CHANNELS, 200, "eeg")
    info.set_montage("colin27_1005", on_missing="ignore")
    x = np.random.default_rng(42).normal(size=(16, 2000))*1e-6
    raw = mne.io.RawArray(x, info, first_samp=123, verbose=False)
    onsets, codes = zip(*events)
    raw.set_annotations(mne.Annotations(onsets, [0]*len(events), codes))
    raw.save(tmp_path / "session_raw.fif", verbose=False)
    master = tmp_path / "master.csv"
    master.write_text("subject,type,full_date,recording_id,repaired_file\n"
                      "test,Trn1,2025-01-01,a,session_raw.fif\n")
    return master, x


def test_variable_delay_and_anchors(tmp_path):
    master, x = _record(tmp_path, [(0, "768"), (1, "769"), (2.25, "Stim/781"), (4, "800"),
                                   (5, "768"), (6, "770"), (6.75, "781"), (8.25, "800")])
    for name, (anchor, offset) in WINDOWS.items():
        raw = list(read_wap(master, "test", [1], anchor=anchor, interval=(offset, offset+1)))
        trials, ledger = session(master, "test", "Trn1", 1, name)
        json.dumps(ledger, allow_nan=False)
        assert [row["next_781_s"] for row in ledger] == [1.25, .75]
        assert [t.trial for t in trials] == [323, 1323]
        assert [t.label for t in trials] == [0, 1]
        assert ledger[0]["feedback_overlap"] == (anchor == "781")
        assert ledger[0]["marker_in_window"] == (name == "start0")
        for t, transformed in zip(raw, trials, strict=True):
            start = t.trial - 123 + round(offset*200)
            if anchor == "781":
                start += round(t.metadata["next_781_s"]*200)
            np.testing.assert_allclose(t.data, x[:, start:start+200], rtol=1e-6)
            assert transformed.data.shape == (14, 200)
            assert transformed.time_origin == anchor and transformed.tmin == offset


@pytest.mark.parametrize("event", ["768", "800", "BAD boundary"])
def test_marker_must_be_unique_and_local(tmp_path, event):
    master, _ = _record(tmp_path, [(1, "769"), (1.5, event), (2, "781"), (3, "770"),
                                  (3.25, "781"), (3.5, "781"), (6, "769"), (7, "781"),
                                  (8, event)])
    valid, ledger = session(master, "test", "Trn1", 1, "start250")
    assert not valid
    assert [row["exclusions"][0] for row in ledger] == [
        "missing_781", "ambiguous_781", "trial_boundary"]
    assert [row["next_781_s"] for row in ledger] == [None, None, 1.0]


def test_no_borrowing_from_next_cue(tmp_path):
    master, _ = _record(tmp_path, [(1, "769"), (4, "770"), (5.25, "781")])
    trials, ledger = session(master, "test", "Trn1", 1, "start0")
    assert len(trials) == 1 and trials[0].label == 1
    assert ledger[0]["exclusions"] == ["missing_781"]
    assert len(session(master, "test", "Trn1", 1, "cue")[0]) == 2
