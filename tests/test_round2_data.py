import json
from dataclasses import replace

import mne
import numpy as np
import pytest

from motor_imagery import pilot, round2_data as rd
from motor_imagery.datasets.core import Trial


def source(window="early_cue", fs=200, marker=1.25):
    start, stop = rd.WINDOWS[window]
    info = mne.create_info(rd.WAP_CHANNELS, fs, "eeg")
    info.set_montage("colin27_1005", on_missing="ignore")
    x = np.random.default_rng(42).normal(size=(16, round((stop - start)*fs))) * 1e-6
    return Trial("wap", "synthetic", 1, "r", 1, "Trn1", 769, 0, x, info, start,
                 "annotation", metadata={"next_781_s": marker})


def test_per_window_loading(tmp_path):
    trial = source()
    path = tmp_path / "synthetic_raw.fif"
    raw = mne.io.RawArray(np.tile(trial.data, 7), trial.info, verbose=False)
    raw.set_annotations(mne.Annotations([0.5, 2], [0, 0], ["769", "781"]))
    raw.save(path, verbose=False)
    master = tmp_path / "master.csv"
    master.write_text("subject,type,full_date,recording_id,repaired_file\n"
                      f"synthetic,Trn1,2025-01-01,r,{path.name}\n")
    windows = rd.load_windows(master, "synthetic", "Trn1", 1)
    selected = rd.load_windows(master, "synthetic", "Trn1", 1, windows=["pre"])
    assert list(selected) == ["pre"]
    trials, ledger = rd.transform(selected["pre"], "pre", "5-35", "original")
    assert trials == [] and ledger[0]["exclusions"] == ["incomplete"]
    assert rd.transform([], "pre", "8-30", "average") == ([], [])
    assert windows.keys() == rd.WINDOWS.keys()
    assert windows["pre"][0].exclusions == ("incomplete",)
    for name in windows:
        if name != "pre":
            assert not windows[name][0].exclusions
            assert windows[name][0].metadata["next_781_s"] == 1.5


@pytest.mark.parametrize("window", rd.WINDOWS)
@pytest.mark.parametrize("fs", [512, 2000])
def test_grid_and_feedback(window, fs):
    t = source(window, fs=fs)
    trials, ledger = rd.transform([t], window, "8-30", "average")
    start, stop = rd.WINDOWS[window]
    assert trials[0].data.shape == (14, round((stop - start) * 200))
    assert trials[0].info["sfreq"] == 200
    np.testing.assert_allclose(trials[0].data.mean(axis=0), 0, atol=1e-15)
    assert ledger[0]["feedback_overlap"] == (stop > 1.25)
    assert ledger[0]["marker_in_window"] == (start <= 1.25 < stop)


def test_pilot_equivalence_and_qc():
    a = source(marker=None)
    b = replace(a, trial=2, data=a.data.copy())
    b.data[14] = 2.
    c = replace(a, trial=3, data=np.zeros_like(a.data))
    d = replace(a, trial=4, data=None, exclusions=("incomplete",))
    e = replace(a, trial=5, data=a.data * 100)
    trials, ledger = rd.transform([a, b, c, d, e], "early_cue", "5-35", "original")
    json.dumps(ledger, allow_nan=False)
    assert [t.trial for t in trials] == [1, 2, 5]
    assert ledger[0]["feedback_overlap"] is None
    assert ledger[1]["interpolated"] == ["CP2"]
    assert ledger[2]["exclusions"] == ["too_many_bad_channels"]
    assert ledger[3]["exclusions"] == ["incomplete"]
    for raw, result in zip([a, b, e], trials, strict=True):
        np.testing.assert_allclose(result.data, pilot.clean(raw).data, atol=1e-15)
    assert np.ptp(b.data[14]) == 0
    assert b.info["bads"] == []


@pytest.mark.parametrize("fs", [200, 2000])
def test_broad_notches_and_input_validation(fs):
    t = source("extended", fs=fs)
    times = np.arange(2*fs) / fs
    signal = np.sin(2 * np.pi * np.array([10, 50, 60])[:, None] * times)
    t.data[:] = signal.sum(axis=0) * 1e-6
    trials, _ = rd.transform([t], "extended", "0.1-75", "original")
    power = abs(signal[:, ::fs // 200] @ trials[0].data[0])
    assert max(power[1:]) < 0.2 * power[0]
    with pytest.raises(ValueError, match="window"):
        rd.transform([t], "pre", "5-35", "original")
    with pytest.raises(ValueError, match="reference"):
        rd.transform([t], "extended", "5-35", "invalid")
