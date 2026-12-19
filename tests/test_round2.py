import csv
import json
from argparse import Namespace
from zipfile import ZipFile

import mne
import numpy as np
from threadpoolctl import threadpool_limits

from motor_imagery import round2 as bench
from motor_imagery.datasets.wap import WAP_CHANNELS
from motor_imagery.round2_eval import shuffled_targets


def test_permutations_preserve_blocks():
    train = dict(y=np.tile([0, 1], 6), keys=[("wap", "x", "Trn1", 1, i//6, i) for i in range(12)])
    folds = [(np.arange(6), np.arange(6,12)), (np.arange(6,12), np.arange(6))]
    permutations = shuffled_targets(train, folds, True, 99, 42)
    assert permutations.shape == (99, 12)
    assert (permutations.reshape(99,2,6).sum(axis=2) == 3).all()
    assert len(np.unique(permutations, axis=0)) > 1


def test_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    master = tmp_path / "master.csv"
    info = mne.create_info(WAP_CHANNELS, 200, "eeg")
    info.set_montage("colin27_1005", on_missing="ignore")
    rng = np.random.default_rng(42)
    with master.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject", "type", "full_date", "recording_id", "repaired_file"])
        for d in range(1,11):
            for task in ("Trn1", "BarTr1"):
                file = tmp_path / f"{task}{d}_raw.fif"
                writer.writerow(["private", task, f"2025-01-{d:02}", f"{task}{d}", file.name])
                if d in (4,6,8):
                    raw = mne.io.RawArray(rng.normal(size=(16,4000))*1e-6, info, verbose=False)
                    raw.set_annotations(mne.Annotations(np.arange(1,17,2), [0]*8, ["769","770"]*4))
                    raw.save(file, verbose=False)
    jobs, omitted = bench.schedule(master)
    assert [d["day"] for d in jobs["private"]] == [4,6,8]
    monkeypatch.setattr(bench, "WINDOWS", {"early_cue": (.25,1.25)})
    monkeypatch.setattr(bench, "BANDS", ("5-35",))
    monkeypatch.setattr(bench, "REFERENCES", ("original",))
    args = Namespace(output=tmp_path/"report", master=master, seed=42, dataset="wap",
                     time_origin="annotation", permutations=3, refresh=False)
    with mne.use_log_level("ERROR"), threadpool_limits(limits=1):
        encoders, status = bench.initialize("random", 42)
        first = bench.run(args, jobs, omitted, encoders, status)
        second = bench.run(args, jobs, omitted, encoders, status)
    assert first["cache_hits"] == 0 and second["cache_hits"] == 1
    assert first["group"] == second["group"]
    assert len(first["permutations"]) == 8
    counts, = first["quality"].values()
    assert counts["scheduled"] == 11 and counts["included"] == 48
    assert not (counts["session_errors"] or counts["model_errors"] or counts["encoder_errors"])
    assert "Tiny-random-L03-channel" in {r["model"] for r in first["group"]}
    with ZipFile(next(args.output.glob("*/report.zip"))) as z:
        assert set(z.namelist()) == {"summary.json","group.csv","paired_differences.csv"}
        assert all(b"private" not in z.read(name) for name in z.namelist())
        assert json.loads(z.read("summary.json"))["people"] == 1
