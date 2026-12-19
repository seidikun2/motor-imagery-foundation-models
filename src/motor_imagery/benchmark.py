"""Avaliação intrassessão em lote. Processa uma sessão por vez, sem enviar dados."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import mne
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from .baselines import make_models
from .datasets import read_stieger, read_wap, validated
from .datasets.cohort import local_stieger, stieger_subjects
from .datasets.wap import canonical_condition, wap_inventory
from .evaluation import evaluate
from .preprocessing import Preprocessing, prepare
from .reporting import summarize


def _arguments(argv):
    parser = argparse.ArgumentParser(prog="python -m motor_imagery.benchmark", description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    selection = common.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true", help="Todos os participantes")
    selection.add_argument("--subjects", nargs="+")
    common.add_argument("--sessions", nargs="+", type=int)
    common.add_argument("--local", type=Path, default=Path("configs/local.yaml"))
    common.add_argument("--profile", type=Path)
    common.add_argument("--output", type=Path, default=Path("results/baselines"))
    common.add_argument("--seed", type=int, default=42)
    sources = parser.add_subparsers(dest="dataset", required=True)
    wap = sources.add_parser("wap", parents=[common])
    wap.add_argument("--master", type=Path)
    wap.add_argument("--conditions", nargs="+", help="Por padrão, todos os tipos, separadamente")
    wap.set_defaults(time_origin="annotation")
    stieger = sources.add_parser("stieger", parents=[common])
    stieger.add_argument("--directory", type=Path)
    stieger.add_argument("--download", action="store_true")
    stieger.add_argument("--time-origin", required=True, choices=["target", "feedback"])
    args = parser.parse_args(argv)
    if args.sessions and (min(args.sessions) < 1 or len(set(args.sessions)) != len(args.sessions)):
        parser.error("Use sessões positivas e distintas")
    if not 0 <= args.seed < 2**32:
        parser.error("Semente fora do intervalo de 32 bits")
    return args


def _master(path):
    if path:
        return Path(path).expanduser()
    # Também reconhecer a disposição local descrita pelo protótipo.
    candidates = [Path("data/wap/final_master.csv")]
    for desktop in ("Área de trabalho", "Desktop"):
        candidates.append(Path.home() / desktop / "WAP China Results/signal_repair_pass2/final_master.csv")
    found = [p for p in candidates if p.is_file()]
    if len(found) != 1:
        raise ValueError("Indique --master ou wap_master em configs/local.yaml para localizar final_master.csv")
    return found[0]


def _plan(args):
    paths = {}
    if args.local.exists() or args.local != Path("configs/local.yaml"):
        paths = yaml.safe_load(args.local.read_text()) or {}
    if args.dataset == "wap":
        source = _master(args.master or paths.get("wap_master"))
        inventory = wap_inventory(source, args.conditions)
        if args.conditions and {canonical_condition(c) for c in args.conditions} - {c for _, c, _ in inventory}:
            raise ValueError("Condição solicitada ausente no master")
        if args.subjects and set(args.subjects) - {s for s, _, _ in inventory}:
            raise ValueError("Participante solicitado ausente no master para as condições selecionadas")
        pairs = sorted({(s, c) for s, c, _ in inventory if args.all or s in args.subjects})
        if args.sessions:
            jobs = [(s, c, n) for s, c in pairs for n in args.sessions]
        else:
            jobs = [key for key in inventory if args.all or key[0] in args.subjects]
    else:
        source = Path(args.directory or paths.get("stieger_root", "data/stieger")).expanduser()
        people = stieger_subjects() if args.all else list(map(int, args.subjects))
        if not set(people).issubset(stieger_subjects()) or len(set(people)) != len(people):
            raise ValueError("Use participantes distintos entre 1 e 62")
        jobs = [(str(s), "LR", n) for s in people for n in (args.sessions or [1])]
    if not jobs:
        raise ValueError("Nenhuma sessão selecionada")
    return source, jobs


def _trials(args, source, job, profile):
    subject, condition, session = job
    if args.dataset == "wap":
        start, stop = profile.window_s
        if profile.baseline_s:
            start = min(start, profile.baseline_s[0])
            stop = max(stop, profile.baseline_s[1])
        yield from read_wap(source, subject, [session], condition=condition, interval=(start, stop))
    else:
        path = local_stieger(source, int(subject), session, download=args.download)
        manifest = path.with_suffix(".mat.figshare.json")
        provenance = json.loads(manifest.read_text()) if manifest.exists() else None
        for trial in read_stieger(path, subject, session, time_origin=args.time_origin):
            trial.metadata["figshare"] = provenance
            yield trial


def _config(args, profile):
    package = Path(__file__).parent
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=package,
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    code = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        code.update(path.read_bytes())
    packages = ("numpy", "scipy", "scikit-learn", "pyriemann", "mne", "pandas")
    return dict(dataset=args.dataset, seed=args.seed, profile=asdict(profile),
                time_origin=args.time_origin, commit=commit, source_sha256=code.hexdigest(),
                versions={p: version(p) for p in packages})


def _save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def _session(args, source, job, profile, config, cache, audit):
    """Fingerprint actual model inputs so that changed data cannot reuse old results."""
    trials, ledger = [], []
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    reasons = Counter()
    for raw in validated(_trials(args, source, job, profile)):
        trial = prepare(raw, profile)
        reasons.update(trial.exclusions)
        ledger.append(dict(key=raw.key, label=raw.label, event=raw.event, exclusions=trial.exclusions,
                           source_rate=raw.info["sfreq"], bads=raw.info["bads"],
                           channels=trial.info.ch_names, metadata=trial.metadata,
                           sfreq=trial.info["sfreq"], tmin=trial.tmin,
                           samples=0 if trial.data is None else trial.data.shape[-1]))
        if not trial.exclusions:
            trials.append(trial)
            digest.update(trial.data.tobytes())
    audit.update(total=len(ledger), included=len(trials), exclusions=dict(reasons),
                 left=sum(t.label == 0 for t in trials), right=sum(t.label == 1 for t in trials))
    if not trials:
        raise ValueError(f"Nenhuma tentativa válida: {dict(reasons)}")
    digest.update(json.dumps(ledger, sort_keys=True, allow_nan=False).encode())
    key = digest.hexdigest()
    result_file = cache / f"{key}.json"
    audit["session_file"] = str(result_file.relative_to(cache.parent))
    audit["cached"] = result_file.is_file()
    if audit["cached"]:
        return json.loads(result_file.read_text())["evaluation"]

    models = make_models(trials[0].info["sfreq"], args.seed)
    result = evaluate(trials, models, args.seed)
    payload = dict(config=config, trials=ledger, keys=[t.key for t in trials], evaluation=result)
    if any("error" in data for data in result["models"].values()):
        # Preserve partial results but retry failed sessions on the next invocation.
        result_file = cache / f"{key}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}.json"
        audit["session_file"] = str(result_file.relative_to(cache.parent))
    _save(result_file, payload)
    return result


def main(argv=None):
    args = _arguments(argv)
    default = "wap_baseline" if args.dataset == "wap" else "stieger_interpolate"
    profile = Preprocessing(**yaml.safe_load((args.profile or Path(f"configs/{default}.yaml")).read_text()))
    try:
        source, jobs = _plan(args)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Erro no inventário: {exc}") from exc
    config = _config(args, profile)
    root = args.output / args.dataset
    cache = root / "sessions"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    output = root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(mode=0o700)
    _save(output / "config.json", dict(config, jobs=jobs))
    print(f"{len({job[0] for job in jobs})} participantes, {len(jobs)} sessões. Saída: {output}", flush=True)
    rows, failures = [], 0
    with threadpool_limits(limits=1), mne.use_log_level("WARNING"), (output / "audit.jsonl").open("x") as log:
        for i, job in enumerate(jobs, 1):
            start = perf_counter()
            identity = dict(dataset=args.dataset, subject=job[0], condition=job[1], session=job[2])
            audit = dict(identity, errors={})
            try:
                result = _session(args, source, job, profile, config, cache, audit)
                audit["protocol"] = result["protocol"]
                for name, data in result["models"].items():
                    if "error" in data:
                        audit["errors"][name] = data["error"]
                    else:
                        rows.append(dict(identity, protocol=result["protocol"], model=name, **data["metrics"]))
            except Exception as exc:
                audit["errors"]["session"] = f"{type(exc).__name__}: {exc}"
            audit["seconds"] = perf_counter() - start
            log.write(json.dumps(audit, allow_nan=False) + "\n")
            log.flush()
            failures += bool(audit["errors"])
            state = "falha" if audit["errors"] else ("cache" if audit["cached"] else "ok")
            print(f"[{i}/{len(jobs)}] {state}, {audit.get('included', 0)} tentativas, "
                  f"{audit['seconds']:.1f} s", flush=True)
            if audit["errors"]:
                print("Falha na sessão ou nos modelos", ", ".join(audit["errors"]),
                      f"(audit.jsonl, linha {i})", flush=True)

    pd.DataFrame(rows).to_csv(output / "sessions.csv", index=False)
    summarize(rows, output, seed=args.seed)
    if rows:
        group = pd.read_csv(output / "group.csv", keep_default_na=False)
        print(group[["condition", "protocol", "model", "n", "balanced_accuracy"]]
              .round(4).to_string(index=False))
    print(f"{len(jobs) - failures}/{len(jobs)} sessões completas. Relatórios: {output}")
    if failures:
        raise SystemExit(f"{failures} sessões com falhas. Confira audit.jsonl e repita o comando.")


if __name__ == "__main__":
    main()
