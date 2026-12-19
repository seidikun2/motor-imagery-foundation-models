import csv
import json
from zipfile import ZipFile

import mne
import numpy as np
import pandas as pd

from motor_imagery import round4
from motor_imagery.datasets.wap import WAP_CHANNELS
from motor_imagery.round4_eval import design


def test_loso_excludes_whole_person_and_preserves_days():
    labels = {(p, d, task): np.tile([0, 1], 6)
              for p in (1, 2, 3) for d in (1, 2, 4) for task in ("Trn1", "BarTrn1")}
    jobs = design(labels, 5, 42)
    assert jobs == design(labels, 5, 42)
    assert len(jobs) == 9 + 3 + 3
    for name, train, tests in jobs:
        if name == "LOSO":
            person = tests[0][0]
            assert tests == [(person, d, "Trn1") for d in (1, 2, 4)]
            for donor in {1, 2, 3} - {person}:
                y = np.concatenate([labels[k][i] for k, i in train if k[0] == donor])
                assert np.bincount(y).tolist() == [5, 5]
            assert all(k[0] != person and k[2] == "Trn1" for k, _ in train)
        if name == "Previous_to_Trn":
            assert train[0][0][1] == 1 and tests[0][1] == 2


def test_integrated_round4(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    info = mne.create_info(WAP_CHANNELS, 200, "eeg")
    info.set_montage("colin27_1005", on_missing="ignore")
    rng = np.random.default_rng(42)
    master = tmp_path / "master.csv"
    with master.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject", "type", "full_date", "recording_id", "repaired_file"])
        for p in (1, 2):
            for d in (1, 2, 3):
                for task in ("Trn1", "BarTr1"):
                    file = tmp_path / f"{p}{task}{d}_raw.fif"
                    writer.writerow([f"private{p}", task, f"2025-01-{d:02}", file.stem, file.name])
                    if d == 3:
                        continue
                    raw = mne.io.RawArray(rng.normal(size=(16,4000))*1e-6, info, verbose=False)
                    raw.set_annotations(mne.Annotations(np.arange(1,17) - np.tile([0,.5], 8), [0]*16, ["769","781","770","781"]*4))
                    raw.save(file, verbose=False)
    output = tmp_path / "out"
    args = ["--master", str(master), "--output", str(output), "--windows", "start250", "cue",
            "--sizes", "xtiny", "--random-only", "--seeds", "42", "43"]
    result = round4.main(args)
    assert result["completed"] == 8 and result["cache_hits"] == 0
    assert result["quality"]["start250"]["marker_delay_s"]["Trn1"]["median"] == .5
    assert round4.main(args)["cache_hits"] == 8
    with ZipFile(sorted(output.glob("*/report.zip"))[-1]) as z:
        assert all(b"private" not in z.read(n) for n in z.namelist())
        assert json.loads(z.read("summary.json"))["total"] == 8
        scores = pd.read_csv(z.open("group.csv"))
        assert set(scores.experiment) == {"LOSO", "Previous_to_Trn", "Trn_to_Bar"}
        assert "xtiny-random-mean" in set(scores.model)
        assert scores.n.min() == 2
        assert set(pd.read_csv(z.open("timing.csv")).reference) == {"cue"}


def test_common_trials_by_identity():
    key = (1, 1, "Trn1")
    labels, selected = round4.align({"cue": {key: {"a": 0, "b": 1, "c": 1}},
                                     "start250": {key: {"c": 1, "a": 0}}})
    assert labels[key].tolist() == [0, 1]
    assert selected == {"cue": {key: [0, 2]}, "start250": {key: [1, 0]}}
