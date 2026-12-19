"""Resumo agregado de canais constantes, amplitudes e unidades declaradas no GDF."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .wap import WAP_CHANNELS


def header_units(path):
    """Read only GDF unit fields. Use the same version boundary as MNE."""
    with path.open("rb") as stream:
        signature = stream.read(8)
        if not signature.startswith(b"GDF "):
            raise ValueError("Invalid GDF")
        legacy = float(signature[4:]) < 1.9
        stream.seek(252)
        count = int.from_bytes(stream.read(4 if legacy else 2), "little")
        if not 1 <= count <= 4096:
            raise ValueError("Invalid channel count")
        stream.seek(256 + (96 if legacy else 102) * count)
        width = 8 if legacy else 2
        fields = stream.read(width * count)
        if len(fields) != width * count:
            raise ValueError("Truncated header")
    if legacy:
        units = [fields[i:i+8].strip(b" \x00").decode("latin1") for i in range(0, len(fields), 8)]
        return dict(Counter(u if u in {"uV", "µV", "mV", "V", "nV"} else "unknown" for u in units))
    return dict(Counter(f"code_{int(u)}" for u in np.frombuffer(fields, dtype="<u2")))


def summarize(quality, master):
    amplitudes = defaultdict(list)
    flat = defaultdict(Counter)
    failed, runs, headers = Counter(), set(), Counter()
    with quality.open() as stream:
        for line in stream:
            row = json.loads(line)
            if "error" in row:
                failed[row["session"][1]] += 1
                continue
            _, _, task, _, run, _ = row["key"]
            runs.add(run)
            if row["exclusions"]:
                continue
            if tuple(row["channels"]) != WAP_CHANNELS:
                raise ValueError("Ordem de canais diferente do template WAP")
            values = row["metrics"]["ptp_uv"]
            amplitudes[task].append(values)
            flat[task][sum(v == 0 for v in values)] += 1
    with master.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["recording_id"] not in runs:
                continue
            runs.remove(row["recording_id"])
            try:
                units = header_units(master.parent / Path(row["gdf_file"]).expanduser())
                headers[", ".join(f"{n}x {u}" for u, n in sorted(units.items()))] += 1
            except (OSError, ValueError):
                headers["unreadable"] += 1
    report = dict(header_profiles=headers, unmatched_recordings=len(runs),
                  failed_sessions=failed, conditions={})
    for task, rows in amplitudes.items():
        data = np.asarray(rows)
        channels = {}
        for name, values in zip(WAP_CHANNELS, data.T, strict=True):
            active = values[values > 0]
            channels[name] = dict(flat=int(sum(values == 0)), ptp_ge_1000_uv=int(sum(values >= 1000)),
                                  active_p50_p95=np.percentile(active, [50, 95]).round(3).tolist()
                                  if active.size else None)
        report["conditions"][task] = dict(windows=len(rows), flat_count_histogram=flat[task],
            median_channel_ptp_p50_p95=np.percentile(np.median(data, axis=1), [50, 95]).tolist(),
            channels=channels)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", type=Path, default=Path("results/wap-quality/quality.jsonl"))
    parser.add_argument("--master", type=Path, default=Path("results/wap-index/candidates.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/wap-quality/check.json"))
    args = parser.parse_args()
    report = summarize(args.quality, args.master)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(args.output)


if __name__ == "__main__":
    main()
