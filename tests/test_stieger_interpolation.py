"""Compara rejeição e interpolação na mesma sessão MAT sintética."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from motor_imagery.datasets.__main__ import main


def test_stieger_bad_channel_profiles(tmp_path):
    channels = (
        "AF3 AF4 C1 C2 C3 C4 C5 C6 CP1 CP2 CP3 CP4 CP5 CP6 CPz Cz "
        "F1 F2 F3 F4 F5 F6 F7 F8 FC1 FC2 FC3 FC4 FC5 FC6 FCz FT7 FT8 "
        "Fp1 Fp2 Fpz Fz O1 O2 Oz P1 P2 P3 P4 P5 P6 P7 P8 PO3 PO4 PO5 "
        "PO6 PO7 PO8 POz Pz T7 T8 TP7 TP8"
    ).split()
    rng = np.random.default_rng(42)
    data, times, trials = [np.empty(3, object) for _ in range(3)]
    for i, target in enumerate([2, 1, 2]):
        times[i] = np.arange(-2000, 3361)
        data[i] = rng.normal(size=(60, times[i].size))
        trials[i] = dict(tasknumber=1, runnumber=1, targetnumber=target,
                         artifact=int(i == 2), triallength=0.36, resultind=4361)
    info = dict(label=np.array(channels, object), noisechan=channels.index("C3") + 1)
    session = dict(SRATE=1000, data=data, time=times, chaninfo=info, TrialData=trials)
    savemat(tmp_path / "S1_Session_1.mat", {"BCI": session})

    configs = Path(__file__).resolve().parents[1] / "configs"
    args = ["stieger", "--subject", "1", "--sessions", "1", "--time-origin", "target",
            "--directory", str(tmp_path)]
    rejected = tmp_path / "rejected"
    with pytest.raises(ValueError, match="sem tentativas válidas"):
        main(args + ["--profile", str(configs / "conventional.yaml"), "--output", str(rejected)])
    rows = [json.loads(line) for line in (rejected / "trials.jsonl").read_text().splitlines()]
    assert [row["exclusions"] for row in rows] == [["bad_channel"], ["bad_channel"], ["artifact"]]
    assert all(row["interpolated_channels"] == [] for row in rows)

    output = tmp_path / "interpolated"
    main(args + ["--profile", str(configs / "stieger_interpolate.yaml"), "--output", str(output)])
    summary = json.loads((output / "summary.json").read_text())
    assert summary["sessions"]["1"] == dict(total=3, included=2, excluded=1, left=1, right=1, artifact=1)
    assert summary["channel_quality"]["1"] == {
        "bad_channels": ["C3"], "interpolated_channels": ["C3"]
    }
    left, right, artifact = [
        json.loads(line) for line in (output / "trials.jsonl").read_text().splitlines()
    ]
    assert [left["label"], right["label"]] == [0, 1]
    for row in (left, right):
        assert row["interpolated_channels"] == ["C3"]
        assert row["channels"] == channels
        assert row["samples"] == 300 and row["sfreq"] == 200
        assert row["metadata"]["time_unit"] == "ms"
    assert artifact["exclusions"] == ["artifact"]
    assert artifact["interpolated_channels"] == [] and artifact["samples"] == 0
