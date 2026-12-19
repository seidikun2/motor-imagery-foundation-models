"""Segundo benchmark WAP para todos os participantes elegíveis."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import mne
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .benchmark import _config, _save
from .datasets.wap import _session_rows
from .pilot import plan, TASKS, compare, PROFILE
from .round2_data import BANDS, REFERENCES, WINDOWS, CHANNELS, load_windows, transform
from .round2_eval import permute, null_report
from .round2_stats import summarize
from .tiny import load_tiny
from .tiny_layers import extract

REVISION = "ac2d45b0aa5da5dd93c96b5ae90b2204d1b9a769"
PRIMARY = ("early_cue", "5-35", "original")


def schedule(master):
    """Exclude pilot days and reserve the last fifth, rounded up, per person."""
    pairs = plan(master, float("inf"))
    people = sorted({key[0] for key, _ in _session_rows(master, TASKS)})
    jobs = {}
    for person in people:
        dates = pairs.get(person, [])
        stop = len(dates) * 4 // 5
        if stop < 6:
            continue
        ranks = (4, (4 + stop) // 2, stop)
        jobs[person] = [dict(day=d, phase=p, date=dates[d-1][0], sessions=dates[d-1][1])
                        for d, p in zip(ranks, ("early", "middle", "late"), strict=True)]
    return jobs, len(people) - len(jobs)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprints(master, jobs):
    chosen = {(p, t, d["sessions"][t]) for p, days in jobs.items() for d in days for t in TASKS}
    hashes = defaultdict(list)
    for key, rows in _session_rows(master, TASKS):
        if key in chosen:
            for _, row in rows:
                value = next((row[k] for k in ("final_repaired_file", "repaired_file", "gdf_file")
                              if (row.get(k) or "").strip()), "")
                path = master.parent / Path(value.strip()).expanduser()
                try:
                    hashes[key[0]].append(digest(path))
                except OSError:
                    hashes[key[0]].append(None)
    return hashes


def initialize(source, seed):
    if source == "hub":
        from huggingface_hub import snapshot_download
        kwargs = dict(repo_id="facebook/universal-brain-tiny", revision=REVISION,
                      allow_patterns=["config.json", "model.safetensors"])
        try:
            path = snapshot_download(**kwargs, local_files_only=True)
            if not all((Path(path)/f).is_file() for f in kwargs["allow_patterns"]):
                raise FileNotFoundError
        except (OSError, ValueError):
            path = snapshot_download(**kwargs)
        models, status = load_tiny(path, seed)
        status["Tiny-pretrained"]["revision"] = REVISION
    else:
        models, status = load_tiny(source, seed)
    if source != "random" and "Tiny-pretrained" not in models:
        raise RuntimeError(f"Tiny indisponível: {status}. Confira --tiny e a conexão ao Hub.")
    # Cache identity includes the realized random encoder, not just its seed.
    state = hashlib.sha256()
    for name, tensor in sorted(models["Tiny-random"].state_dict().items()):
        state.update(name.encode())
        state.update(tensor.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    status["Tiny-random"]["weights_sha256"] = state.hexdigest()
    return models, status


def batch(records, spec, models, audit):
    valid, ledger = transform(records, *spec)
    audit["ledger"] = ledger
    if not valid:
        return None
    x = np.stack([t.data for t in valid])
    data = {"EEG": x, "QC-only": np.array([
        [c in t.metadata["interpolated_channels"] for c in CHANNELS] for t in valid
    ], dtype=float)}
    for name, model in models.items():
        try:
            reps = extract(model, x, valid[0].info)
            data.update({f"{name}-{key}": values for key, values in reps.items()})
        except Exception as exc:
            audit.setdefault("embedding_errors", {})[name] = f"{type(exc).__name__}: {exc}"
    return dict(data=data, y=np.array([t.label for t in valid]), keys=[t.key for t in valid])


def read_days(master, person, days, window):
    raw = {}
    for d, task in product(days, TASKS):
        try:
            value = load_windows(master, person, task, d["sessions"][task], windows=[window])[window]
        except (OSError, ValueError, RuntimeError, IndexError, EOFError) as exc:
            value = f"{type(exc).__name__}: {exc}"
        raw[d["day"], task] = value
    return raw


def evaluate(batches, day, first, seed, permutations):
    trn, bar = (batches.get(t) for t in TASKS)
    tests = [("Trn1", trn, trn), ("BarTrn1", bar, bar), ("Trn_to_Bar", trn, bar)]
    if day != first[0]:
        tests.append(("Trn_first_to_later", first[1], trn))
    results = {}
    for name, train, test in tests:
        if train is None or test is None:
            results[name] = {"skip": "missing_session"}
            continue
        if min(np.bincount(train["y"], minlength=2)) < 2 or len(set(test["y"])) < 2:
            results[name] = {"skip": "insufficient_classes"}
            continue
        result = compare(train, test, seed)
        if permutations:
            result["null"] = permute(train, test, result, permutations, seed)
        results[name] = result
    return results


def block(raw, days, spec, models, seed, permutations):
    entries = []
    start = perf_counter()
    for i, d in enumerate(days):
        sessions, batches = {}, {}
        for task in TASKS:
            records = raw[d["day"], task]
            audit = sessions[task] = {}
            if isinstance(records, str):
                audit["error"] = records
                continue
            try:
                batches[task] = batch(records, spec, models, audit)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                audit["error"] = f"{type(exc).__name__}: {exc}"
        if i == 0:
            first = (d["day"], batches.get("Trn1"))
        tests = evaluate(batches, d["day"], first, seed + i, permutations if spec == PRIMARY else 0)
        entries.append(dict(**d, audit=sessions, tests=tests))
    return dict(entries=entries, elapsed=perf_counter()-start)


def collect(payload, person, spec, rows, nulls, counts):
    window, band, reference = spec
    for entry in payload["entries"]:
        for audit in entry["audit"].values():
            counts["session_errors"] += int("error" in audit)
            counts["encoder_errors"] += len(audit.get("embedding_errors", {}))
            for item in audit.get("ledger", []):
                if item["exclusions"]:
                    counts["excluded"] += 1
                    counts.update(item["exclusions"])
                else:
                    counts["included"] += 1
                    counts["interpolated"] += int(bool(item["interpolated"]))
                    counts["possible_feedback"] += int(item["feedback_overlap"] is True)
                    counts["unknown_feedback"] += int(item["feedback_overlap"] is None)
        for experiment, result in entry["tests"].items():
            counts["scheduled"] += 1
            if "skip" in result:
                counts[result["skip"]] += 1
                continue
            counts["model_errors"] += len(result["errors"])
            protocol = result["protocol"]
            for name, score in result["scores"].items():
                rows.append(dict(person=person, day=entry["day"], phase=entry["phase"],
                                 experiment=experiment, protocol=protocol, window=window,
                                 band=band, reference=reference, model=name, score=score))
                if name in result.get("null", {}):
                    nulls[experiment, protocol, name][person].append([score, *result["null"][name]])


def configuration(args, status):
    config = _config(args, PROFILE)
    del config["profile"]
    config["versions"].update({pkg: version(pkg) for pkg in ("universal-brain", "torch", "neuraltrain")})
    return dict(**config, encoders=status, master_sha256=digest(args.master), channels=CHANNELS,
                windows=WINDOWS, bands=BANDS, references=REFERENCES, permutations=args.permutations)


def partial(payload):
    return any(
        any("error" in audit or audit.get("embedding_errors") for audit in entry["audit"].values())
        or any(test.get("errors") for test in entry["tests"].values())
        for entry in payload["entries"]
    )


def run(args, jobs, omitted, models, status):
    start = perf_counter()
    config = configuration(args, status)
    print("Conferindo arquivos para retomada...", flush=True)
    hashes = fingerprints(args.master, jobs)
    cache = args.output / "cache"
    cache.mkdir(parents=True, mode=0o700, exist_ok=True)
    root = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root.mkdir(mode=0o700)
    _save(root / "plan.json", dict(config=config, jobs=list(jobs.values())))
    rows, nulls, quality = [], defaultdict(lambda: defaultdict(list)), {}
    hits = 0
    with (root / "manifest.jsonl").open("x") as log:
        for index, (person, days) in enumerate(jobs.items(), 1):
            for window in WINDOWS:
                raw = None
                for band, ref in product(BANDS, REFERENCES):
                    spec = (window, band, ref)
                    key = json.dumps([config, index, days, hashes[person], spec], sort_keys=True)
                    target = cache / (hashlib.sha256(key.encode()).hexdigest() + ".json")
                    if target.is_file():
                        payload = json.loads(target.read_text())
                        hits += 1
                    else:
                        print(f"P{index:02}/{len(jobs)} · {window} · {band} Hz · {ref}", flush=True)
                        if raw is None:
                            raw = read_days(args.master, person, days, window)
                        payload = block(raw, days, spec, models, args.seed + 10*index, args.permutations)
                        if partial(payload) or target.exists():
                            target = target.with_name(f"{target.stem}-{root.name}.json")
                        _save(target, payload)
                    counts = quality.setdefault("/".join(spec), Counter())
                    collect(payload, index, spec, rows, nulls, counts)
                    log.write(json.dumps(dict(person=index, spec=spec, cache=target.name)) + "\n")
                    log.flush()
                print(f"{len(rows)} resultados · {(perf_counter()-start)/60:.1f} min", flush=True)
    if not rows:
        raise SystemExit(f"Nenhum resultado. Confira {root}/manifest.jsonl e o cache privado.")
    stats = summarize(rows, root, args.seed)
    summary = dict(config=config, people=len(jobs), omitted=omitted, cache_hits=hits,
                   seconds=perf_counter()-start, quality=quality, permutations=null_report(nulls), **stats)
    _save(root / "summary.json", summary)
    with ZipFile(root / "report.zip", "x", compression=ZIP_DEFLATED) as archive:
        for name in ("summary.json", "group.csv", "paired_differences.csv"):
            archive.write(root / name, name)
    print("Relatório agregado", root / "report.zip")
    for field in ("session_errors", "encoder_errors", "model_errors", "missing_session", "insufficient_classes"):
        print(field, sum(q[field] for q in quality.values()))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, default=Path("results/wap-index/candidates.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/wap-round2"))
    parser.add_argument("--tiny", default="hub", help="hub, pasta local ou random para teste sem pesos")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--permutations", type=int, default=99)
    parser.add_argument("--plan-only", action="store_true")
    parser.set_defaults(dataset="wap", time_origin="annotation")
    args = parser.parse_args(argv)
    if args.permutations < 1:
        parser.error("--permutations deve ser positivo")
    jobs, omitted = schedule(args.master)
    if not jobs:
        parser.error("Nenhum participante tem dias pareados suficientes")
    print(f"{len(jobs)} participantes, {3*len(jobs)} dias pareados, {omitted} inelegíveis", flush=True)
    if args.plan_only:
        return
    torch.set_num_threads(1)
    with threadpool_limits(limits=1), mne.use_log_level("ERROR"):
        models, status = initialize(args.tiny, args.seed)
        run(args, jobs, omitted, models, status)


if __name__ == "__main__":
    main()
