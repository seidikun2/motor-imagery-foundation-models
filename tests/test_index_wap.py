"""Verificar o inventário e a leitura com GDF 1.25 artificial."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from motor_imagery.datasets.index_wap import _identify, scan
from motor_imagery.datasets.wap import read_wap, wap_inventory


def _write_gdf(path):
    # Dois canais int16, seis registros de um segundo, eventos de modo 1.
    fixed = (b"GDF 1.25" + b" " * 160 + b"2025020212300000" +
             struct.pack("<q44xqIII", 768, 6, 1, 1, 2))
    channels = (b"C3".ljust(16) + b"C4".ljust(16) + b" " * 160 + b"uV".ljust(8) * 2 +
                struct.pack("<4d4q", -100, -100, 100, 100, -32768, -32768, 32767, 32767)
                + b" " * 160 + struct.pack("<4i64x", 200, 200, 3, 3))
    data = np.arange(2400, dtype="<i2").tobytes()
    events = struct.pack("<BBBBIIIHH", 1, 200, 0, 0, 2, 201, 801, 769, 770)
    path.write_bytes(fixed + channels + data + events)


def test_originals_to_trials(tmp_path):
    root, output = tmp_path / "input", tmp_path / "audit"
    folder = root / "XX 2025-02"
    folder.mkdir(parents=True)
    file = folder / "test_BarTrn1_01.GDF"
    _write_gdf(file)
    original = file.read_bytes()
    (folder / "test_Trn2.gdf").write_bytes(b"bad")
    (folder / "zcopy.GDF").symlink_to(file)
    summary = scan(root, output)
    assert summary["files"] == 3
    assert summary["issues"]["symbolic_link"] == summary["issues"]["read_error"] == 1
    assert summary["conditions"] == {"BarTrn1": 1}
    assert "XX" not in (output / "summary.json").read_text()
    rows = [json.loads(line) for line in (output / "inventory.jsonl").read_text().splitlines()]
    valid, = [r for r in rows if not r["issues"]]
    assert valid["events"] == {"769": 1, "770": 1}
    master = output / "candidates.csv"
    assert wap_inventory(master) == [("XX", "BarTrn1", 1)]
    trials = list(read_wap(master, "XX", [1], condition="BarTrn1", interval=(0.5, 2)))
    assert [t.label for t in trials] == [0, 1]
    assert trials[0].data.shape == (2, 300)
    assert original == file.read_bytes()
    with pytest.raises(FileExistsError):
        scan(root, output)


def test_require_unambiguous_metadata():
    assert _identify(Path("XX 2025-02/Trn1/20250204.gdf"), "") == (
        "XX", "Trn1", "2025-02-04", [])
    assert _identify(Path("XX 2025-02/BarTrn2.gdf"), "")[-1] == ["missing_day"]
    assert _identify(Path("XX 2025-02/Trn1.gdf"), "2025-03-01")[-1] == ["date_conflict"]
    assert "ambiguous_task" in _identify(Path("XX 2025-02/Trn1/BarTrn1.gdf"), "")[-1]
    assert "unknown_task" in _identify(Path("XX 2025-02/other.gdf"), "")[-1]


def test_folder_day_and_two_task_spellings(tmp_path):
    root, output = tmp_path / "input", tmp_path / "audit"
    folder = root / "XXX 2025-02" / "02"
    folder.mkdir(parents=True)
    for code, task in enumerate(["BarTrn1", "BarTr1"], 1):
        _write_gdf(folder / f"{code:03}XXX_{task}_2025.02.02_08.01.02.gdf")
    _write_gdf(folder / "003YYY_Trn1_2025.02.02_09.01.02.gdf")
    _write_gdf(folder / "004XXX_Trn1_2025.02.03_10.01.02.gdf")
    report = scan(root, output)
    assert report["events"] == {"769": 4, "770": 4}
    assert report["conditions"] == {"BarTrn1": 2}
    assert report["observed_tasks"]["BarTr1"] == 1
    master = output / "candidates.csv"
    assert wap_inventory(master, ["BarTr1"]) == [("XXX", "BarTrn1", 1)]
    trials = list(read_wap(master, "XXX", [1], condition="BarTr1"))
    assert {t.metadata["original_condition"] for t in trials} == {"BarTr1", "BarTrn1"}
    assert all(t.metadata["control"] == "closed_loop_bars" for t in trials)
    assert all(t.condition == "BarTrn1" for t in trials)
    assert report["issues"] == {"subject_conflict": 1, "date_conflict": 1}
    assert report["sessions"] == 1 and report["single_file_sessions"] == 0
    assert report["subjects"] == 1 and report["files_with_lr_events"] == 4
    assert _identify(Path("XX 2025-01/09/002XX_Trn2.gdf"), "") == (
        "XX", "Trn2", "2025-01-09", [])


def test_check_wap_units_and_flat(tmp_path):
    from motor_imagery.datasets.check_wap import header_units, summarize
    from motor_imagery.datasets.wap import WAP_CHANNELS

    gdf = tmp_path / "example.gdf"
    _write_gdf(gdf)
    assert header_units(gdf) == {"uV": 2}
    gdf.write_bytes(b"GDF 2.20" + bytes(244) + struct.pack("<HH", 16, 0)
                    + bytes(102 * 16) + struct.pack("<H", 4275) * 16)
    master = tmp_path / "master.csv"
    master.write_text("recording_id,gdf_file\nr,example.gdf\n")
    row = dict(key=["wap", "private", "Trn1", 1, "r", 1], channels=WAP_CHANNELS,
               exclusions=[], metrics={"ptp_uv": [0, 1000] + [10] * 14})
    quality = tmp_path / "quality.jsonl"
    quality.write_text(json.dumps(row) + "\n" + json.dumps(dict(session=["private", "Trn1", 2],
                                                              error="private")))
    report = summarize(quality, master)
    assert report["header_profiles"] == {"16x code_4275": 1}
    assert "private" not in json.dumps(report)
    trn = report["conditions"]["Trn1"]
    assert trn["flat_count_histogram"] == {1: 1}
    assert trn["channels"]["FC1"]["active_p50_p95"] is None
    assert trn["channels"]["FCz"]["ptp_ge_1000_uv"] == 1
    assert trn["median_channel_ptp_p50_p95"] == [10, 10]


def test_signal_inspection(tmp_path):
    from motor_imagery.datasets.inspect_wap import inspect
    source = tmp_path / "private.gdf"
    _write_gdf(source)
    output = tmp_path / "report"
    report = inspect(source, output)
    assert report["valid"] == 2
    assert all(c["matches"] for c in report["calibration"]["channels"])
    assert report["calibration"]["channels"][0]["digital"] == [-32768, 32767]
    assert report["calibration"]["channels"][1]["observed_digital"] == [200, 2399]
    assert report["trials"][0]["cue_s"] == 1
    assert "private" not in (output / "summary.json").read_text()
    assert (output / "signal.png").stat().st_size > 1000
