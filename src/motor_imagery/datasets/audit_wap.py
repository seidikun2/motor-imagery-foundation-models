"""Audita janelas WAP originais em lote, sem treinar, reparar ou excluir por amplitude."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import welch

from .core import validated
from .wap import read_wap, wap_inventory


def metrics(data, fs):
    """Per-channel descriptive metrics for one valid window, in acquisition order."""
    uv = data * 1e6
    f, psd = welch(uv, fs=fs, nperseg=min(round(fs), uv.shape[1]), axis=-1)
    result = {
        "ptp_uv": np.ptp(uv, axis=1),
        "sd_uv": uv.std(axis=1),
        "max_abs_uv": np.abs(uv).max(axis=1),
        "flat": np.ptp(uv, axis=1) == 0,
        "extreme_fraction": ((uv == uv.min(axis=1, keepdims=True)) |
                             (uv == uv.max(axis=1, keepdims=True))).mean(axis=1),
    }
    for name, low, high in (("mu", 8, 13), ("beta", 13, 30), ("line50", 49, 52),
                            ("line60", 59, 62)):
        if fs / 2 >= high:
            band = (f >= low) & (f < high)
            result[f"{name}_uv2"] = psd[:, band].sum(axis=1) * (f[1] - f[0])
    return {k: v.tolist() for k, v in result.items()}


def audit(master, output, conditions, sessions=None):
    jobs = [job for job in wap_inventory(master, conditions) if not sessions or job[2] in sessions]
    if not jobs:
        raise ValueError("Nenhuma sessão selecionada")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    counts = defaultdict(Counter)
    amplitudes = defaultdict(list)
    window = (0.5, 2.0)
    with (output / "quality.jsonl").open("x") as stream:
        for index, (person, task, day) in enumerate(jobs, 1):
            total = counts[task]
            total["sessions"] += 1
            local = Counter()
            peaks, rows = [], []
            try:
                trials = read_wap(master, person, [day], condition=task, interval=window)
                for t in validated(trials):
                    row = dict(key=t.key, channels=t.info.ch_names, sfreq=t.info["sfreq"],
                               metadata=t.metadata, exclusions=t.exclusions, label=t.label)
                    if t.exclusions:
                        local["excluded"] += 1
                        local.update(t.exclusions)
                    else:
                        m = metrics(t.data, t.info["sfreq"])
                        row["metrics"] = m
                        peaks.append(max(m["ptp_uv"]))
                        local["windows_with_flat_channel"] += int(any(m["flat"]))
                        local["right" if t.label else "left"] += 1
                    rows.append(json.dumps(row, allow_nan=False) + "\n")
            except (OSError, ValueError, RuntimeError, IndexError, EOFError) as exc:
                total["failed_sessions"] += 1
                stream.write(json.dumps(dict(session=[person, task, day], error=str(exc))) + "\n")
            else:
                stream.writelines(rows)
                total.update(local)
                total["sessions_below_two_per_class"] += int(min(local["left"], local["right"]) < 2)
                amplitudes[task].extend(peaks)
            if index % 25 == 0:
                print(f"{index}/{len(jobs)} sessões", flush=True)
    report = {"window_s": window, "conditions": dict(counts)}
    for task, values in amplitudes.items():
        if values:
            counts[task]["max_channel_ptp_uv_p50_p95_p99"] = np.percentile(values, [50, 95, 99]).tolist()
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, default=Path("results/wap-index/candidates.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", default=["Trn1", "BarTrn1"])
    parser.add_argument("--sessions", nargs="+", type=int)
    args = parser.parse_args()
    report = audit(args.master, args.output, args.conditions, args.sessions)
    print(json.dumps(report, indent=2))
    if any(v["failed_sessions"] for v in report["conditions"].values()):
        raise SystemExit("Há sessões com erro. Confira quality.jsonl localmente.")


if __name__ == "__main__":
    main()
