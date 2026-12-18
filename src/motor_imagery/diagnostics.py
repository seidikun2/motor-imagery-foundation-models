"""Report resources on the current machine without exporting hostnames or paths."""

import argparse
import json
import os
import platform
import shutil
import subprocess
from importlib import metadata
from pathlib import Path

import torch


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _field(path, key):
    for line in _read(path).splitlines():
        name, _, value = line.partition(":")
        if name.strip() == key:
            return value.strip()
    return ""


def _memory_bytes(key):
    value = _field(Path("/proc/meminfo"), key).split()
    return int(value[0]) * 1024 if value else None


def _limits(root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    """Return tightest visible cgroup v2 caps, including ancestor quotas."""
    group = next(
        (line[3:] for line in _read(membership).splitlines() if line.startswith("0::")),
        "",
    )
    current = (root / group.lstrip("/")).resolve()
    quotas = []
    memory = []
    while current.is_relative_to(root):
        cpu = _read(current / "cpu.max").split()
        if len(cpu) == 2 and cpu[0].isdigit() and int(cpu[1]) > 0:
            quotas.append(int(cpu[0]) / int(cpu[1]))
        cap = _read(current / "memory.max")
        if cap.isdigit():
            memory.append(int(cap))
        if current == root:
            break
        current = current.parent
    return {
        "cpu_quota_cores": min(quotas, default=None),
        "memory_limit_bytes": min(memory, default=None),
    }


def _driver_devices():
    """Detect NVIDIA hardware even with CPU-only PyTorch. Null means unknown."""
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    devices = []
    for line in output.splitlines():
        fields = line.rsplit(",", 2)
        if len(fields) == 3:
            name, memory, driver = (item.strip() for item in fields)
            devices.append(
                {
                    "name": name,
                    "vram_bytes": int(memory) * 2**20 if memory.isdigit() else None,
                    "driver": driver,
                }
            )
    return devices


def _versions():
    packages = {}
    for package in (
        "torch", "numpy", "scipy", "mne", "scikit-learn", "pyriemann", "pandas",
        "pytest", "universal-brain", "neuraltrain", "neuralbench", "neuralset",
        "neuralfetch", "huggingface-hub",
    ):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    return packages


def collect(context="unspecified"):
    """Inspect this process and the filesystem containing the working directory."""
    disk = shutil.disk_usage(".")
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    available = torch.cuda.is_available()
    devices = []
    if available:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append({"name": props.name, "vram_bytes": props.total_memory})
    return {
        "context": context,
        "system": platform.system(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "packages": _versions(),
        "cpu": {
            "model": _field(Path("/proc/cpuinfo"), "model name") or platform.processor() or None,
            "logical": os.cpu_count(),
            "affinity": affinity,
            "torch_threads": torch.get_num_threads(),
        },
        "ram": {
            "total_bytes": _memory_bytes("MemTotal"),
            "available_bytes": _memory_bytes("MemAvailable"),
        },
        "cgroup_v2": _limits(),
        "disk": {"total_bytes": disk.total, "free_bytes": disk.free},
        "nvidia_smi": _driver_devices(),
        "torch_cuda": {
            "build_version": torch.version.cuda,
            "available": available,
            "devices": devices,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", choices=["cloud", "local"], default="unspecified")
    print(json.dumps(collect(parser.parse_args().context), indent=2))


if __name__ == "__main__":
    main()
