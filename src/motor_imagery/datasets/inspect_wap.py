"""Inspeção local de uma gravação WAP em GDF 1.x com unidade uV."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
from matplotlib.figure import Figure
from scipy.signal import welch

from .check_wap import header_units
from .gdf import _event_counts
from .wap import WAP_CHANNELS, _apply_template, _segments


def calibration(path, raw):
    """Decode equal-rate GDF 1.x samples independently of MNE's physical scaling."""
    n = len(raw.ch_names)
    with path.open("rb") as stream:
        fixed = stream.read(256)
        if float(fixed[4:8]) >= 1.9 or header_units(path) != {"uV": n}:
            raise ValueError("Esperado GDF 1.x com todos os canais em uV")
        offset = int.from_bytes(fixed[184:192], "little")
        stream.seek(256 + 104 * n)
        lo, hi = np.fromfile(stream, "<f8", 2*n).reshape(2, n)
        dmin, dmax = np.fromfile(stream, "<i8", 2*n).reshape(2, n).astype(float)
        stream.seek(80*n, 1)
        sizes, types = np.fromfile(stream, "<i4", 2*n).reshape(2, n)
    if len(set(sizes)) != 1 or len(set(types)) != 1 or sizes[0] <= 0:
        raise ValueError("Taxas ou formatos heterogêneos")
    dtype = {1:"i1", 2:"u1", 3:"<i2", 4:"<u2", 5:"<i4", 6:"<u4",
             7:"<i8", 8:"<u8", 16:"<f4", 17:"<f8"}[int(types[0])]
    if np.any(dmax <= dmin) or np.any(hi <= lo):
        raise ValueError("Faixas físicas ou digitais inválidas")
    size = int(sizes[0])
    records = np.memmap(path, dtype=dtype, mode="r", offset=offset,
                        shape=(raw.n_times // size, n, size))
    gain = (hi - lo) / (dmax - dmin)
    rows = []
    for i in range(n):
        x = records[:, i, :].reshape(-1).astype(float)
        expected = x * gain[i] + (lo[i] - dmin[i] * gain[i])
        observed = raw.get_data(picks=[i])[0] * 1e6
        if not np.isfinite(observed).all():
            raise ValueError(f"Amostras não finitas no canal {i+1}")
        rows.append(dict(physical_uv=[lo[i], hi[i]], digital=[dmin[i], dmax[i]],
                         uv_per_unit=gain[i], observed_digital=[x.min(), x.max()],
                         at_limits=int(((x == dmin[i]) | (x == dmax[i])).sum()),
                         outside_limits=int(((x < dmin[i]) | (x > dmax[i])).sum()),
                         max_error_uv=float(np.max(np.abs(expected - observed))),
                         matches=bool(np.allclose(expected, observed, rtol=1e-8, atol=1e-6))))
    return dict(version=fixed[4:8].decode().strip(), dtype=dtype, channels=rows)


def figure(output, names, fs, before, after, f, power):
    fig = Figure(figsize=(12, 9), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[2, 1])
    for col, (title, data, color) in enumerate([
        ("Unfiltered", before, "#22628c"), ("5–35 Hz", after, "#00796b")
    ]):
        ax = fig.add_subplot(grid[0, col])
        scale = np.ptp(data, axis=1).max() or 1
        for i, trace in enumerate(data):
            ax.plot(.5 + np.arange(trace.size)/fs, i-(trace-trace.mean())/scale,
                    color=color, lw=.55)
        ax.set(yticks=range(len(names)), yticklabels=names, xlabel="Time from cue (s)",
               title=f"{title}  ·  {scale:.3g} µV per row", xlim=(.5, 2))
        ax.invert_yaxis()
    ax = fig.add_subplot(grid[1, :])
    for x, y, label, color in [(8, 13, "Mu", "#95bfcc"), (13, 30, "Beta", "#f7cd8c")]:
        ax.axvspan(x, y, alpha=.35, label=label, color=color)
    db = 10*np.log10(np.maximum(power, 1e-20))
    ax.plot(f, db.T, color="#aeb6bf", lw=.65)
    ax.plot(f, np.median(db, axis=0), color="#183c58", label="Channel median")
    ax.set(xlim=(0, 80), xlabel="Frequency (Hz)", ylabel="PSD (dB re 1 µV²/Hz)",
           title="Unfiltered spectrum across valid windows")
    ax.legend()
    fig.suptitle("WAP   /   First valid window, centered by channel", fontsize=15)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"signal.{ext}", dpi=300)


def inspect(path, output):
    with mne.io.read_raw_gdf(path, preload=True, verbose=False) as raw:
        fs = raw.info["sfreq"]
        metadata = {}
        _apply_template(raw, metadata)
        report = dict(sfreq=fs, duration_s=raw.n_times/fs, calibration=calibration(path, raw),
                      events=_event_counts(raw.annotations.description),
                      channel_source=metadata["channel_source"], window_s=[.5, 2])
        rows, windows = [], []
        for sample, code, info, _, data, reasons in _segments(raw, (.5, 2)):
            rows.append(dict(cue_s=sample/fs, code=code, exclusions=reasons))
            if not reasons:
                windows.append(data * 1e6)
        if not windows:
            raise ValueError("Nenhuma janela completa")
        names = [name if name in WAP_CHANNELS else f"EEG {i+1}" for i, name in enumerate(info.ch_names)]
        x = np.stack(windows)
        y = mne.filter.filter_data(x, fs, 5, 35, method="iir", phase="zero",
                                   iir_params=dict(order=4, ftype="butter"), verbose=False)
        f, psd = welch(x, fs=fs, nperseg=round(fs), axis=-1)
        power = np.mean(psd, axis=0)
        report.update(channels=names, trials=rows, valid=len(windows),
                      flat_windows_per_channel=(np.ptp(x, axis=2)==0).sum(axis=0).tolist())
        for label, data in [("raw", x), ("filtered", y)]:
            ptp = np.ptp(data, axis=2)
            report[label] = dict(channel_median_ptp_uv=np.median(ptp, axis=0).tolist(),
                                 max_channel_ptp_uv_p50_p95=np.percentile(ptp.max(axis=1), [50,95]).tolist())
        report["mean_power_uv2"] = {
            label: (power[:, (f>=low) & (f<high)].sum(axis=1)*(f[1]-f[0])).tolist()
            for label, low, high in [("slow", 0, 5), ("mu", 8, 13), ("beta", 13, 30),
                                     ("line50", 49, 52), ("line60", 59, 62)]}
        report["markers_s"] = {str(code): [float(a["onset"]) for a in raw.annotations
                                          if a["description"] == str(code)]
                               for code in (768, 786, 781, 800)}
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    figure(output, names, fs, x[0], y[0], f, power)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gdf", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/wap-signal"))
    args = parser.parse_args()
    report = inspect(args.gdf, args.output)
    print("Janelas válidas", report["valid"])
    print("Conversão confere com MNE", all(c["matches"] for c in report["calibration"]["channels"]))
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
