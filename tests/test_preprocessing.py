from dataclasses import replace

import mne
import numpy as np
import pytest

from motor_imagery.datasets import Trial, validated
from motor_imagery.preprocessing import Preprocessing, prepare


@pytest.fixture
def trial():
    names = ["C3", "Cz", "C4", "Fz", "Pz", "F3", "F4", "P3", "P4", "Oz", "Fp1", "Fp2"]
    info = mne.create_info(names, 1000, "eeg")
    info.set_montage("colin27_1020")
    x = np.random.default_rng(42).normal(size=(len(names), 4000)) * 1e-6
    return Trial("stieger", "1", 1, "1", 1, "LR", 2, 0, x, info, -1, "feedback", metadata={"triallength": 3.0})


def test_fixed_montage_and_filter_isolation(trial):
    config = Preprocessing(channels=["C4", "C3"], sampling_hz=200, notch_hz=[50],
                           average_reference=True, bandpass_hz=(5, 35))
    original = trial.data.copy()
    result = prepare(trial, config)
    assert result.info.ch_names == ["C4", "C3"]
    assert result.data.shape == (2, 300) and result.tmin == 0.5
    assert result.info["sfreq"] == 200 and result.info["lowpass"] == 35
    np.testing.assert_allclose(result.data.mean(axis=0), 0, atol=1e-15)
    np.testing.assert_array_equal(original, trial.data)
    trial.data[:, 3000:] = 1
    np.testing.assert_array_equal(prepare(trial, config).data, result.data)
    other = replace(trial, session=2, info=trial.info.copy())
    other.info["bads"] = ["C4"]
    assert prepare(other, config).exclusions == ("bad_channel",)
    assert prepare(trial, config).info.ch_names == ["C4", "C3"]


def test_bad_channels_and_baseline(trial):
    trial.info["bads"] = ["Cz"]
    result = prepare(trial, Preprocessing(bad_channels="drop", baseline_s=(-1, 0)))
    assert result.info.ch_names == [ch for ch in trial.info.ch_names if ch != "Cz"]
    expected = trial.data[0, 1500:3000] - trial.data[0, :1000].mean()
    np.testing.assert_allclose(result.data[0], expected)
    repaired = prepare(trial, Preprocessing(bad_channels="interpolate"))
    assert not repaired.info["bads"] and repaired.metadata["source_bads"] == ["Cz"]
    assert trial.info["bads"] == ["Cz"]


def test_invalid_and_excluded(trial):
    with pytest.raises(ValueError, match="Duplicate"):
        list(validated([trial, trial]))
    with pytest.raises(ValueError, match="time_origin"):
        prepare(replace(trial, time_origin="unknown"), Preprocessing())
    assert prepare(trial, Preprocessing(channels=["Cz", "X"])).exclusions == ("missing_channel",)
    assert prepare(trial, Preprocessing(reject_uv=1)).exclusions == ("peak_to_peak",)
    short = replace(trial, metadata={"triallength": 1.5})
    assert prepare(short, Preprocessing()).exclusions == ("short_trial",)
    assert prepare(trial, Preprocessing(window_s=(0.5, 3.75))).exclusions == ("short_trial",)
    excluded = replace(trial, exclusions=("artifact",), data=None)
    assert prepare(excluded, Preprocessing()) is excluded


@pytest.mark.parametrize("method", ["standard", "robust"])
def test_train_only_normalization_and_windows(trial, method):
    from motor_imagery.preprocessing import fit_normalizer, sliding_windows

    train = prepare(trial, Preprocessing(sampling_hz=200))
    transform = fit_normalizer([train], method)
    expected = transform(train)
    shifted = replace(train, session=2, data=train.data + 1e-3)
    assert transform(shifted).mean() > 10
    np.testing.assert_array_equal(expected, transform(train))
    windows = list(sliding_windows(train))
    assert [w.tmin for w in windows] == pytest.approx([0.5, 0.7, 0.9])
    assert all(w.key == train.key and w.data.shape[1] == 200 for w in windows)


def test_no_accidental_double_processing(trial):
    config = Preprocessing(bandpass_hz=(5, 35))
    with pytest.raises(ValueError, match="already processed"):
        prepare(prepare(trial, config), config)


def test_interpolation_requires_donors_and_positions(trial):
    profile = Preprocessing(bad_channels="interpolate")
    trial.info["bads"] = trial.info.ch_names.copy()
    assert prepare(trial, profile).exclusions == ("all_channels_bad",)
    trial.info["bads"] = ["C3"]
    trial.info.set_montage(None)
    assert prepare(trial, profile).exclusions == ("missing_channel_positions",)


def test_interpolation_ignores_corrupted_channel(trial):
    profile = Preprocessing(bad_channels="interpolate")
    trial.info["bads"] = ["C3"]
    before = prepare(trial, profile)
    trial.data[0] = 100
    after = prepare(trial, profile)
    np.testing.assert_allclose(before.data, after.data)
    np.testing.assert_array_equal(after.data[1:], trial.data[1:, 1500:3000])
    assert after.metadata["interpolated_channels"] == ["C3"]
