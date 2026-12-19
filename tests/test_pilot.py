import csv
import json
from argparse import Namespace

import mne
import numpy as np
from threadpoolctl import threadpool_limits

from motor_imagery import pilot
from motor_imagery.datasets.core import Trial


def source():
    info = mne.create_info(pilot.WAP_CHANNELS, 200, "eeg")
    info.set_montage("colin27_1005", on_missing="ignore")
    x = np.random.default_rng(42).normal(size=(16, 200))*1e-6
    x[14] = 2.
    return Trial("wap", "private", 1, "r", 1, "Trn1", 769, 0, x, info, .25, "annotation")


def test_clean_constants_before_filter():
    raw = source()
    t = pilot.clean(raw)
    assert t.metadata["interpolated_channels"] == ["CP2"]
    assert t.data.shape == (14, 200)
    assert np.ptp(t.data[12]) > 0
    assert np.ptp(raw.data[14]) == 0
    raw.data[:3] = 0
    assert pilot.clean(raw).exclusions == ("too_many_bad_channels",)


def test_paired_pilot(tmp_path, monkeypatch):
    master = tmp_path / "master.csv"
    with master.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject","full_date","type","recording_id","gdf_file"])
        for day in (3, 1, 2):
            for task in ("Trn1", "BarTr1"):
                if day == 1 and task == "BarTr1":
                    continue
                writer.writerow(["private", f"2025-01-0{day}",task, f"{day}{task}", "missing.gdf"])
    assert pilot.plan(master, 1)["private"] == [("2025-01-02", {"Trn1":2,"BarTrn1":1})]
    raw = source()
    rng = np.random.default_rng(44)

    def fake(master, person, task_session, *, condition, interval):
        for i in range(12):
            x = rng.normal(size=(16, 200))*1e-6
            x[i%2] += np.sin(np.arange(200)*np.pi/10)*1e-5
            yield pilot.replace(raw, label=i%2, session=task_session[0], condition=condition,
                                trial=i, data=x)

    monkeypatch.setattr(pilot, "read_wap", fake)
    args = Namespace(master=master, days=2, seed=42, dataset="wap",
                     time_origin="annotation", output=tmp_path)
    with threadpool_limits(limits=1), mne.use_log_level("ERROR"):
        from motor_imagery.tiny import load_tiny
        monkeypatch.setenv("HOME", str(tmp_path))
        models, status = load_tiny("random", 42)
        result = pilot.run(args, models, status)
    assert result["tests"] == 7 and result["skipped"] == 0
    assert result["model_failures"] == {}
    assert result["group"]["Trn_to_Bar/holdout"]["PSD-LR"]["balanced_accuracy"] > .7
    assert len(result["group"]["Trn1/trial"]) == 11
    assert result["group"]["Trn_first_to_later/holdout"]["Tiny-random"]["n_tests"] == 1
    assert "private" not in json.dumps(result)


def test_paired_contrast_only_common_tests():
    rows = [dict(test="a", protocol="trial", person=p, scores=s) for p,s in [
        (1, {"Tiny-pretrained": .9, "PSD-LR": .5}),
        (1, {"Tiny-pretrained": .7, "PSD-LR": .5}),
        (2, {"Tiny-pretrained": .5, "PSD-LR": .6}),
        (2, {"PSD-LR": .2})]]
    result, = pilot.paired_deltas(rows).values()
    assert result["n_people"] == 2 and result["n_tests"] == 3
    assert np.isclose(result["difference"], .10)
