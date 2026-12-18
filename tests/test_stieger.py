"""MATs sintéticos com células de comprimentos diferentes."""

import json

import numpy as np
import pytest
from scipy.io import savemat

from motor_imagery.datasets.stieger import read_stieger


@pytest.fixture
def session():
    data, times, trials = [np.empty(5, object) for _ in range(3)]
    for i, duration in enumerate([1, 2, 6, 3, 5]):
        times[i] = np.arange(-400, duration * 200) / 200
        data[i] = np.ones((3, times[i].size)) * np.array([[10], [20], [30]])
        trials[i] = dict(
            tasknumber=3 if i == 2 else 1,
            targetnumber=1 + i % 2, artifact=int(i == 3), runnumber=i // 2 + 1,
            triallength=duration, resultnumber=2, outcome=["error", "hit", "hit", "error", "timeout"][i],
        )
    return dict(data=data, time=times, SRATE=200, TrialData=trials,
                chaninfo=dict(label=np.array(["C3", "EXTRA", "CZ"], object), noisechan=3))


def test_stieger_preserves_trials_and_native_fields(tmp_path, session):
    path = tmp_path / "session.mat"
    savemat(path, {"BCI": session})
    trials = list(read_stieger(path, 1, 2))
    assert [t.trial for t in trials] == [1, 2, 3, 4, 5]
    assert [t.label for t in trials] == [1, 0, None, 0, 1]
    assert [t.exclusions for t in trials] == [(), (), ("non_lr_task",), ("artifact",), ()]
    assert trials[2].data is None and trials[3].data is None
    assert trials[4].metadata["outcome"] == "timeout"
    assert trials[4].run == "3"
    first = trials[0]
    assert first.metadata["outcome"] == "error"
    assert first.metadata["triallength"] == 1
    assert first.metadata["resultnumber"] == 2 and first.event == 1
    assert first.metadata["original_channels"] == ["C3", "EXTRA", "CZ"]
    json.dumps(first.metadata, allow_nan=False)
    assert first.condition == "LR" and first.time_origin == "unknown"
    assert first.info["sfreq"] == 200 and first.tmin == -2
    assert first.info.ch_names == ["C3", "Cz"] and first.info["bads"] == ["Cz"]
    assert np.isfinite(first.info["chs"][0]["loc"][:3]).all()
    assert first.data.shape == (2, 600)
    np.testing.assert_allclose(first.data[:, 0], [10e-6, 30e-6])
    for origin in ("feedback", "target"):
        other = next(read_stieger(path, 1, 2, time_origin=origin))
        assert other.time_origin == origin and other.tmin == first.tmin
        np.testing.assert_array_equal(other.data, first.data)
    with pytest.raises(ValueError, match="time_origin"):
        next(read_stieger(path, 1, 2, time_origin="guess"))


def test_stieger_single_trial_nonfinite(tmp_path, session):
    for key in ("TrialData", "data", "time"):
        session[key] = session[key][:1]
    session["data"][0][0, 0] = np.nan
    session["chaninfo"]["noisechan"] = []
    path = tmp_path / "single.mat"
    savemat(path, {"BCI": session})
    trial, = read_stieger(path, "01", 1)
    assert trial.info["bads"] == []
    assert trial.data is None and trial.exclusions == ("nonfinite",)


@pytest.mark.parametrize("error", ["time", "channels", "bad_index", "count", "shape", "duration"])
def test_stieger_invalid_session(tmp_path, session, error):
    if error == "time":
        session["time"][0][1] += 0.1
    elif error == "channels":
        session["chaninfo"]["label"][1] = "cz"
    elif error == "bad_index":
        session["chaninfo"]["noisechan"] = 0
    elif error == "count":
        session["time"] = session["time"][:-1]
    elif error == "shape":
        session["data"][0] = session["data"][0][:, :-1]
    elif error == "duration":
        session["TrialData"][0]["triallength"] = -1
    path = tmp_path / "invalid.mat"
    savemat(path, {"BCI": session})
    with pytest.raises(ValueError):
        list(read_stieger(path, 1, 1))


def test_stieger_audit_cli(tmp_path, session):
    from motor_imagery.datasets.__main__ import main

    savemat(tmp_path / "S1_Session_2.mat", {"BCI": session})
    output = tmp_path / "audit"
    args = ["stieger", "--subject", "1", "--sessions", "2",
            "--directory", str(tmp_path), "--output", str(output)]
    main(args)
    rows = [json.loads(line) for line in (output / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 5 and rows[0]["time_origin"] == "unknown"
    assert not rows[0]["metadata"]["figshare_verified"]
    assert rows[-1]["metadata"]["outcome"] == "timeout"
    with pytest.raises(FileExistsError):
        main(args)
    output = tmp_path / "prepared"
    profile = tmp_path / "profile.yaml"
    profile.write_text("channels: [C3]\n")
    args = args[:-1] + [str(output), "--profile", str(profile)]
    with pytest.raises(SystemExit):
        main(args)
    main(args + ["--time-origin", "feedback"])
    counts = json.loads((output / "summary.json").read_text())["sessions"]["2"]
    assert counts == dict(total=5, included=2, excluded=3, short_trial=1,
                          non_lr_task=1, artifact=1, left=1, right=1)


@pytest.mark.parametrize("rate", [200, 1000])
def test_time_units_same_epoch(tmp_path, session, rate):
    """Same clock, stored as seconds or milliseconds, same samples."""
    from motor_imagery.preprocessing import Preprocessing, prepare

    session["SRATE"] = rate
    for field in ("time", "data", "TrialData"):
        session[field] = session[field][1:2]
    grid = np.arange(-2 * rate, 2 * rate)
    session["data"][0] = np.tile(grid, (3, 1))
    path = tmp_path / "clock.mat"
    for unit, scale in (("ms", 1000), ("s", 1)):
        session["time"][0] = (grid * scale / rate).astype(np.float32)
        savemat(path, {"BCI": session})
        trial, = read_stieger(path, 1, 1, time_origin="feedback")
        assert trial.tmin == -2
        assert trial.metadata["time_unit"] == unit
        assert trial.metadata["zero_sample"] == 2 * rate
        assert trial.metadata["triallength"] == 2
        result = prepare(trial, Preprocessing(channels=["C3"]))
        np.testing.assert_allclose(result.data[0], np.arange(rate // 2, 2 * rate) * 1e-6)


@pytest.mark.parametrize("error", ["offset", "nan", "gap", "drift", "truncated"])
def test_invalid_ms_clock(tmp_path, session, error):
    t = session["time"][0] * 1000
    if error == "offset":
        t += 5
    elif error == "nan":
        t[2] = np.nan
    elif error == "gap":
        t[450:] += 5
    elif error == "drift":
        t *= 1.01
    elif error == "truncated":
        t = t[:400]
        session["data"][0] = session["data"][0][:, :400]
    session["time"][0] = t
    path = tmp_path / "broken.mat"
    savemat(path, {"BCI": session})
    with pytest.raises(ValueError, match="tentativa 1.*SRATE=200"):
        next(read_stieger(path, 1, 1))


def test_target_clock_keeps_fast_trials_without_result_samples(tmp_path, session):
    from dataclasses import replace

    from motor_imagery.preprocessing import Preprocessing, prepare

    for key in ("TrialData", "data", "time"):
        session[key] = session[key][:1]
    session["SRATE"] = 1000
    session["TrialData"][0].update(triallength=0.36, resultind=4361)
    session["time"][0] = np.arange(-2000, 3361)
    session["data"][0] = np.tile(np.arange(5361), (3, 1))
    session["chaninfo"]["noisechan"] = []
    path = tmp_path / "fast.mat"
    savemat(path, {"BCI": session})
    trial, = read_stieger(path, 1, 1, time_origin="target")
    assert trial.metadata["result_time_s"] == 2.36
    assert trial.metadata["control_offset_s"] == 2
    cue = prepare(trial, Preprocessing())
    assert cue.data.shape == (2, 1500)
    assert cue.data[0, -1] == pytest.approx(3999e-6)
    exact = prepare(trial, Preprocessing(window_s=(0.5, 2.36)))
    assert exact.data[0, -1] == pytest.approx(4359e-6)
    late = prepare(trial, Preprocessing(window_s=(0.5, 2.361)))
    assert late.exclusions == ("short_trial",)
    wrong = prepare(replace(trial, time_origin="feedback"), Preprocessing())
    assert wrong.exclusions == ("inconsistent_time_origin",)
    for result, reason in [(None, "missing_result_index"), (6000, "invalid_result_index")]:
        altered = replace(trial, metadata={"triallength": 0.36, "resultind": result})
        assert prepare(altered, Preprocessing()).exclusions == (reason,)
