"""Auditoria local de uma seleção explícita de sessões."""

import argparse
import json
import subprocess
from importlib.metadata import version
from time import perf_counter
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from . import download_stieger, read_stieger, read_wap, validated
from ..preprocessing import Preprocessing, prepare


def _records(args, profile):
    paths = {}
    if args.local.is_file():
        paths = yaml.safe_load(args.local.read_text()) or {}
    elif args.local != Path("configs/local.yaml"):
        raise FileNotFoundError(args.local)
    if args.dataset == "wap":
        master = args.master or paths.get("wap_master")
        if not master:
            raise ValueError("Indique --master ou wap_master")
        bounds = (-0.5, 2.0)
        if profile:
            bounds = profile.window_s
            if profile.baseline_s:
                bounds = (min(bounds[0], profile.baseline_s[0]),
                          max(bounds[1], profile.baseline_s[1]))
        yield from read_wap(master, args.subject, args.sessions,
                            condition=args.condition, interval=bounds)
    else:
        directory = Path(args.directory or paths.get("stieger_root", "data/stieger")).expanduser()
        for session in args.sessions:
            path = directory / f"S{args.subject}_Session_{session}.mat"
            cached = path.with_suffix(".mat.figshare.json").exists()
            if args.download or (cached and path.is_file()):
                path = download_stieger(directory, args.subject, session)
            manifest = path.with_suffix(".mat.figshare.json")
            provenance = json.loads(manifest.read_text()) if manifest.is_file() else None
            for trial in read_stieger(path, args.subject, session, time_origin=args.time_origin):
                trial.metadata["figshare_verified"] = args.download or cached
                trial.metadata["figshare"] = provenance
                yield trial


def _row(source, result):
    return {
        "key": source.key, "event": source.event, "label": source.label,
        "time_origin": source.time_origin, "source_tmin": source.tmin,
        "source_sfreq": source.info["sfreq"], "source_channels": source.info.ch_names,
        "interpolated_channels": result.metadata.get("interpolated_channels", []),
        "bads": source.info["bads"], "metadata": source.metadata,
        "exclusions": result.exclusions, "channels": result.info.ch_names,
        "positioned_channels": sum(
            bool(np.isfinite(ch["loc"][:3]).all() and np.any(ch["loc"][:3]))
            for ch in result.info["chs"]
        ),
        "tmin": result.tmin, "sfreq": result.info["sfreq"],
        "samples": 0 if result.data is None else result.data.shape[1],
    }


def audit(args, profile):
    """Write private incremental records. Only a complete run has a summary."""
    start = perf_counter()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    counts = {s: Counter(total=0, included=0, excluded=0, left=0, right=0)
              for s in args.sessions}
    quality = {s: {"bad_channels": set(), "interpolated_channels": set()} for s in args.sessions}
    with (args.output / "trials.jsonl").open("x") as stream:
        for source in validated(_records(args, profile)):
            result = prepare(source, profile) if profile else source
            row = _row(source, result)
            quality[source.session]["bad_channels"].update(row["bads"])
            quality[source.session]["interpolated_channels"].update(row["interpolated_channels"])
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            count = counts[source.session]
            count["total"] += 1
            if result.exclusions:
                count["excluded"] += 1
                count.update(result.exclusions)
            else:
                count["included"] += 1
                count[("left", "right")[result.label]] += 1

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    report = {"commit": commit, "elapsed_s": perf_counter() - start,
              "versions": {p: version(p) for p in ("mne", "numpy", "scipy", "requests")},
              "dataset": args.dataset, "subject": args.subject, "sessions": counts,
              "profile": asdict(profile) if profile else None,
              "time_origin": args.time_origin if args.dataset == "stieger" else "annotation"}
    report["channel_quality"] = {
        session: {name: sorted(values) for name, values in fields.items()}
        for session, fields in quality.items()
    }
    with (args.output / "summary.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    for session, count in counts.items():
        print(f"Participante {args.subject}, sessão {session}", dict(count))
        channels = report["channel_quality"][session]
        print("Canais marcados como ruins", channels["bad_channels"])
        print("Canais interpolados nas tentativas incluídas", channels["interpolated_channels"])
        if count["bad_channel"]:
            print("Confira a política bad_channels do perfil e a montagem antes de repetir.")
        if count["included"] and (not count["left"] or not count["right"]):
            print("Atenção: faltam classes para avaliação binária nesta sessão.")
    if any(not c["included"] for c in counts.values()):
        raise ValueError("Sessão sem tentativas válidas. Consulte trials.jsonl")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m motor_imagery.datasets", description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--local", type=Path, default=Path("configs/local.yaml"))
    common.add_argument("--output", type=Path, required=True, help="Diretório privado novo")
    common.add_argument("--profile", type=Path, help="YAML de pré-processamento opcional")
    common.add_argument("--subject", required=True)
    common.add_argument("--sessions", nargs="+", required=True, type=int)
    sources = parser.add_subparsers(dest="dataset", required=True)
    wap = sources.add_parser("wap", parents=[common])
    wap.add_argument("--master", type=Path)
    wap.add_argument("--condition", default="Trn1")
    stieger = sources.add_parser("stieger", parents=[common])
    stieger.add_argument("--directory", type=Path)
    stieger.add_argument("--time-origin", default="unknown", choices=("unknown", "target", "feedback"))
    stieger.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)
    if min(args.sessions) < 1 or len(args.sessions) != len(set(args.sessions)):
        parser.error("Use sessões positivas e distintas")
    if args.dataset == "stieger":
        if not args.subject.isdecimal() or int(args.subject) < 1:
            parser.error("Participante Stieger deve ser inteiro positivo")
        args.subject = int(args.subject)
        if args.profile and args.time_origin == "unknown":
            parser.error("Confirme --time-origin antes de segmentar Stieger")
    profile = Preprocessing(**yaml.safe_load(args.profile.read_text())) if args.profile else None
    audit(args, profile)


if __name__ == "__main__":
    main()
