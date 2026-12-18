import json
import sys
from types import SimpleNamespace

from motor_imagery import diagnostics


def test_cpu_only_cli(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["diagnostics", "--context", "cloud"])
    monkeypatch.setattr(diagnostics.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(diagnostics, "_driver_devices", lambda: None)
    diagnostics.main()
    report = json.loads(capsys.readouterr().out)
    assert report["context"] == "cloud"
    assert report["packages"]["torch"]
    assert report["torch_cuda"]["devices"] == []
    assert report["torch_cuda"]["available"] is False
    assert report["disk"]["total_bytes"] >= report["disk"]["free_bytes"] >= 0


def test_visible_gpu(monkeypatch):
    cuda = diagnostics.torch.cuda
    monkeypatch.setattr(cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda, "device_count", lambda: 1)
    props = SimpleNamespace(name="GPU", total_memory=2**30)
    monkeypatch.setattr(cuda, "get_device_properties", lambda index: props)
    monkeypatch.setattr(
        diagnostics.subprocess, "check_output", lambda *a, **kw: "GPU, 1024, 570.1\n"
    )
    report = diagnostics.collect()
    assert report["nvidia_smi"][0]["vram_bytes"] == 2**30
    assert report["torch_cuda"]["devices"] == [{"name": "GPU", "vram_bytes": 2**30}]


def test_nested_cgroup_limits(tmp_path):
    membership = tmp_path / "membership"
    membership.write_text("0::/job")
    child = tmp_path / "job"
    child.mkdir()
    (tmp_path / "cpu.max").write_text("150000 100000")
    (tmp_path / "memory.max").write_text("max")
    (child / "cpu.max").write_text("max 100000")
    (child / "memory.max").write_text("2048")
    assert diagnostics._limits(tmp_path, membership) == {
        "cpu_quota_cores": 1.5,
        "memory_limit_bytes": 2048,
    }
