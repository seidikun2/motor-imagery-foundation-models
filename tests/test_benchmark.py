"""Executar o lote completo em arquivos sintéticos de várias pessoas."""

import json

import mne
import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from motor_imagery import benchmark


def _record(path, seed):
    rng = np.random.default_rng(seed)
    info = mne.create_info(16, 200, "eeg")
    x = rng.normal(size=(16, 200 * 25)) * 1e-6
    raw = mne.io.RawArray(x, info, verbose=False)
    onsets = np.arange(1, 25, 3)
    raw.set_annotations(mne.Annotations(onsets, 0, ["769", "770"] * 4))
    raw.save(path, verbose=False)


def _audit(output):
    file = sorted(output.glob("*/audit.jsonl"))[-1]
    return file.parent, [json.loads(row) for row in file.read_text().splitlines()]


def test_wap_batch(tmp_path, monkeypatch):
    folder = tmp_path / "wap"
    master = tmp_path / "final_master.csv"
    records = []
    for person, day, condition in [("01", 1, "Trn1"), ("01", 2, "Trn1"),
                                    ("02", 1, "Trn1"), ("02", 2, "BarTrn1")]:
        for run in (1, 2):
            path = tmp_path / f"{len(records)}_raw.fif"
            _record(path, len(records))
            records.append(dict(subject=person, type=condition, full_date=f"2025-01-0{day}",
                                recording_id=run, final_repaired_file=path.name))
    pd.DataFrame(records).to_csv(master, index=False)
    args = ["wap", "--master", str(master), "--all", "--output", str(tmp_path)]
    benchmark.main(args)
    run, audit = _audit(folder)
    assert len(audit) == 4 and all(a["included"] == 16 and not a["errors"] for a in audit)
    assert (run / "balanced_accuracy.png").stat().st_size > 1000
    group = pd.read_csv(run / "group.csv")
    assert len(group) == 16
    assert group.groupby("condition").n.unique().map(list).to_dict() == {"BarTrn1": [1], "Trn1": [2]}
    assert len(pd.read_csv(run / "sessions.csv")) == 32
    result = json.loads((folder / audit[0]["session_file"]).read_text())
    assert result["keys"][0][1] == "01"
    assert result["evaluation"]["protocol"] == "run"
    assert len(result["evaluation"]["splits"]) == 2

    # Uma nova gravação ausente não invalida as demais sessões.
    records.append(dict(subject="03", type="Trn1", full_date="2025-01-01",
                        recording_id=1, final_repaired_file="missing_raw.fif"))
    pd.DataFrame(records).to_csv(master, index=False)
    monkeypatch.setattr(benchmark, "evaluate", lambda *a: pytest.fail("unexpected refit"))
    with pytest.raises(SystemExit, match="1 sessões"):
        benchmark.main(args)
    second, audit = _audit(folder)
    assert second != run and all(a["cached"] for a in audit[:4])
    assert "FileNotFoundError" in audit[4]["errors"]["session"]
    assert len(pd.read_csv(second / "sessions.csv")) == 32


def test_stieger_batch(tmp_path):
    data, times, records = [np.empty(16, object) for _ in range(3)]
    rng = np.random.default_rng(42)
    for i in range(16):
        times[i] = np.arange(-2000, 3000, 5)
        data[i] = rng.normal(size=(8, 1000))
        records[i] = dict(tasknumber=1, runnumber=1+i//8, targetnumber=1+i%2,
                          artifact=0, triallength=0.5, resultind=901)
    info = dict(label=np.array("F3 F4 P3 P4 C3 C4 Cz Pz".split(), object), noisechan=[])
    savemat(tmp_path / "S1_Session_1.mat", {"BCI": dict(
        SRATE=200, data=data, time=times, chaninfo=info, TrialData=records)})
    args = ["stieger", "--subjects", "1", "--directory", str(tmp_path),
            "--output", str(tmp_path), "--time-origin", "target"]
    benchmark.main(args)
    run, audit = _audit(tmp_path / "stieger")
    assert len(audit) == 1 and audit[0]["included"] == 16
    assert len(pd.read_csv(run / "sessions.csv")) == 8
    benchmark.main(args + ["--seed", "13"])
    _, audit = _audit(tmp_path / "stieger")
    assert not audit[0]["cached"]


def test_explicit_cohort():
    with pytest.raises(SystemExit):
        benchmark.main(["wap"])
    _, jobs = benchmark._plan(benchmark._arguments(["stieger", "--all", "--time-origin", "target"]))
    assert jobs == [(str(n), "LR", 1) for n in range(1, 63)]


def test_wap_local_master_auto_selection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(benchmark.Path, "home", lambda: tmp_path)
    with pytest.raises(ValueError, match="master"):
        benchmark._master(None)
    path = tmp_path / "Área de trabalho/WAP China Results/signal_repair_pass2/final_master.csv"
    path.parent.mkdir(parents=True)
    path.touch()
    assert benchmark._master(None) == path
    second = tmp_path / "data/wap/final_master.csv"
    second.parent.mkdir(parents=True)
    second.touch()
    with pytest.raises(ValueError, match="master"):
        benchmark._master(None)
    assert benchmark._master(second) == second
