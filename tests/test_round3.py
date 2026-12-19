import csv
import json
from zipfile import ZipFile

import mne
import numpy as np
import pytest

from motor_imagery import round3
from motor_imagery.datasets.wap import WAP_CHANNELS


def test_nested_and_disjoint():
    y = np.tile([0, 1], 21)
    a = list(round3.subsets(y, 2, 42))
    assert [k for _, k, _ in a] == [1, 2, 5, 10, 20]*2
    for i, (repeat, size, indices) in enumerate(a):
        assert np.bincount(y[indices]).tolist() == [size, size]
        if size > 1:
            assert set(a[i-1][2]) <= set(indices)
    batch = dict(y=y, keys=[("same",)])
    with pytest.raises(ValueError, match="overlap"):
        list(round3.calibration(batch, batch, 2, 42))


def test_longitudinal(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    master = tmp_path / "master.csv"
    info = mne.create_info(WAP_CHANNELS, 200, "eeg")
    info.set_montage("colin27_1005", on_missing="ignore")
    rng = np.random.default_rng(42)
    with master.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject", "type", "full_date", "recording_id", "repaired_file"])
        for d in range(1, 5):
            for task in ("Trn1", "BarTr1"):
                file = tmp_path / f"{task}{d}_raw.fif"
                writer.writerow(["private_id", task, f"2025-01-{d:02}", f"{task}{d}", file.name])
                if d < 4:
                    raw = mne.io.RawArray(rng.normal(size=(16,4000))*1e-6, info, verbose=False)
                    raw.set_annotations(mne.Annotations(np.arange(1,17,2), [0]*8, ["769","770"]*4))
                    raw.save(file, verbose=False)
    assert len(round3.schedule(master)["private_id"]) == 3
    monkeypatch.setattr(round3, "INTERVALS", ("onset",))
    output = tmp_path / "results"
    args = ["--master", str(master), "--output", str(output), "--tiny", "random", "--repeats", "1"]
    round3.main(args)
    files = sorted(output.glob("cache/*.json"))
    assert len(files) == 3
    last = next(r for r in map(lambda p: json.loads(p.read_text()), files) if len(r["audits"]) == 3)
    assert [r["train_day"] for r in last["entries"] if r["size"] == "full"] == [3, 1, 2]
    assert all(not r["errors"] for r in last["entries"])
    assert "Tiny-random-L03-flat" in last["entries"][1]["scores"]
    round3.main(args)
    with ZipFile(sorted(output.glob("*/report.zip"))[-1]) as archive:
        assert json.loads(archive.read("summary.json"))["cache_hits"] == 3
        assert all(b"private_id" not in archive.read(name) for name in archive.namelist())
        assert "MI-12.pdf" in archive.namelist()
