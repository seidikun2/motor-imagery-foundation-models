"""MI-12 · UBM scale, random initializations and leave-one-subject-out transfer."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import mne
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .benchmark import _config, _save
from .pilot import TASKS, CHANNELS, PROFILE
from .round2 import fingerprints, digest
from .round3 import schedule
from .round4_data import WINDOWS, session
from .round4_encoders import load, extract
from .round4_eval import BASELINES, design, evaluate
from .round4_stats import summarize

SIZES = ("tiny", "xtiny", "small", "base")


def identity(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def prepare(args, people, window, folder):
    folder.mkdir(mode=0o700, exist_ok=True)
    trials, paths, errors = {}, {}, []
    counts = Counter()
    delays = {t: [] for t in TASKS}
    for person, (subject, days) in enumerate(people.items(), 1):
        for d in days:
            for task in TASKS:
                key = (person, d["day"], task)
                path = folder / f"{person}-{d['day']}-{task}.npz"
                if not path.exists():
                    try:
                        valid, ledger = session(args.master, subject, task, d["sessions"][task], window)
                    except (OSError, EOFError, IndexError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                        errors.append(dict(key=key, error=str(exc)))
                        continue
                    aligned = []
                    by_key = {tuple(row["key"]): row for row in ledger}
                    for trial in valid:
                        low, high = np.percentile(trial.data, [25, 75], axis=1)
                        if np.any(high <= low):
                            by_key[trial.key]["exclusions"].append("zero_iqr")
                        else:
                            aligned.append(trial)
                    valid = aligned
                    xyz = [ch["loc"][:3] for ch in valid[0].info["chs"]] if valid else []
                    with path.with_suffix(".tmp").open("wb") as stream:
                        np.savez(stream, x=np.asarray([t.data for t in valid]), xyz=xyz,
                                 y=np.asarray([t.label for t in valid], dtype=int), ledger=json.dumps(ledger))
                    path.with_suffix(".tmp").replace(path)
                with np.load(path) as arrays:
                    y = arrays["y"]
                    ledger = json.loads(str(arrays["ledger"]))
                for row in ledger:
                    counts.update(row["exclusions"])
                    if row["next_781_s"] is not None:
                        delays[task].append(row["next_781_s"])
                counts["included"] += len(y)
                counts["excluded"] += len(ledger)-len(y)
                if len(y):
                    paths[key] = path
                    trials[key] = {tuple(r["key"]): r["label"] for r in ledger if not r["exclusions"]}
                    if list(trials[key].values()) != y.tolist():
                        raise ValueError("Cache trial order mismatch")
        print(f"{window} · EEG {person}/{len(people)} · {counts['included']} tentativas", flush=True)
    quality = dict(counts=counts, session_errors=len(errors),
                   marker_delay_s={t: dict(n=len(v), median=float(np.median(v))) if v else dict(n=0)
                                   for t, v in delays.items()})
    return trials, paths, errors, quality


def align(windows):
    """Match exact trial identities before any LOSO subsampling or fitting."""
    labels = {}
    indices = {w: {} for w in windows}
    first = next(iter(windows.values()))
    for key, candidates in first.items():
        tables = {w: data.get(key, {}) for w, data in windows.items()}
        common = [k for k in candidates if all(k in table for table in tables.values())]
        if not common:
            continue
        labels[key] = np.array([candidates[k] for k in common])
        for w, table in tables.items():
            if any(table[k] != candidates[k] for k in common):
                raise ValueError("Conflicting class across windows")
            positions = {k: i for i, k in enumerate(table)}
            indices[w][key] = [positions[k] for k in common]
    return labels, indices


def project(encoder, paths, scratch):
    files = {}
    info = mne.create_info(CHANNELS, 200, "eeg")
    start = perf_counter()
    trials = 0
    elapsed = 0.
    for i, (key, (path, idx)) in enumerate(paths.items()):
        with np.load(path) as arrays:
            x = arrays["x"][idx]
            for ch, xyz in zip(info["chs"], arrays["xyz"], strict=True):
                ch["loc"][:3] = xyz
        before = perf_counter()
        values = extract(encoder, x, info)
        elapsed += perf_counter()-before
        trials += len(x)
        files[key] = scratch / f"{i}.npy"
        np.save(files[key], values)
        if (i+1) % 200 == 0:
            print(f"  {i+1}/{len(paths)} sessões", flush=True)
    cost = dict(trials=trials, extraction_s=elapsed, ms_per_trial=1000*elapsed/trials,
                projection_with_io_s=perf_counter()-start, width=values.shape[1])
    return files, cost


def benchmark(name, encoder, jobs, labels, paths, cache):
    start = perf_counter()
    with TemporaryDirectory(dir=cache) as tmp:
        if encoder is None:
            cost = {}

            def features(key):
                path, idx = paths[key]
                with np.load(path) as batch:
                    return batch["x"][idx]
        else:
            files, cost = project(encoder, paths, Path(tmp))

            def features(key):
                return np.load(files[key], mmap_mode="r")
        result = evaluate(name, jobs, labels, features, 42)
    result["cost"] = dict(**cost, seconds=perf_counter()-start,
                          process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return result


def models(args):
    for name in BASELINES:
        yield name, None, None, None
    for size in args.sizes:
        if not args.random_only:
            source = args.weights / size if args.weights else "hub"
            yield f"{size}-pretrained", size, 42, source
        for seed in args.seeds:
            yield f"{size}-random-{seed}", size, seed, "random"


def publish(root, rows, summary):
    _save(root / "summary.json", summary)
    if not rows:
        return
    summarize(rows, root, summary["config"]["seeds"])
    with ZipFile(root / "report.tmp", "w", compression=ZIP_DEFLATED) as z:
        for name in ("summary.json", "group.csv", "paired.csv", "timing.csv"):
            z.write(root / name, name)
    (root / "report.tmp").replace(root / "report.zip")


def run(args, people):
    config = _config(args, PROFILE)
    config.pop("profile")
    config["versions"].update({pkg: version(pkg) for pkg in ("universal-brain", "neuraltrain", "torch")})
    config.update(windows={k: WINDOWS[k] for k in args.windows}, sizes=args.sizes,
                  seeds=args.seeds, cap=args.cap, channels=CHANNELS, sfreq=200, layer=3,
                  reference="average", band=[.1, 75], duration=1, batch_size=16,
                  random_only=args.random_only, master_sha256=digest(args.master))
    start = perf_counter()
    print("Verificando gravações de desenvolvimento...", flush=True)
    hashes = fingerprints(args.master, people)
    if not any(any(items) for items in hashes.values()):
        raise SystemExit("Nenhuma gravação acessível. Confira o disco e o índice.")
    cache = args.output / "cache"
    cache.mkdir(parents=True, mode=0o700, exist_ok=True)
    root = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root.mkdir(mode=0o700)
    _save(root / "plan.json", dict(config=config, jobs=list(people.values())))
    summary = dict(config=config, people=len(people), total=len(args.windows)*len(list(models(args))),
                   completed=0, cache_hits=0, quality={}, blocks={}, failures={})
    rows, trials, files = [], {}, {}
    for window in args.windows:
        key = identity(config, list(people.values()), list(hashes.values()), window)
        trials[window], files[window], errors, quality = prepare(args, people, window, cache / key)
        summary["quality"][window] = quality
        _save(root / f"{window}.json", dict(input_cache=key, errors=errors))
    labels, indices = align(trials)
    jobs = design(labels, args.cap, args.seed)
    summary["common_trials"] = sum(map(len, labels.values()))
    summary["loso_people"] = sum(name == "LOSO" for name, _, _ in jobs)
    _save(root / "folds.json", dict(folds=jobs, selection={w: list(v.items()) for w, v in indices.items()}))
    if not jobs:
        publish(root, rows, summary)
        raise SystemExit(f"Nenhuma divisão válida após pareamento. Confira {root}/summary.json.")
    errors = any(q["session_errors"] for q in summary["quality"].values())
    for window in args.windows:
        paths = {k: (files[window][k], idx) for k, idx in indices[window].items()}
        key = identity(next(iter(paths.values()))[0].parent.name, list(indices[window].items()))
        for name, size, seed, source in models(args):
            block = f"{window}/{name}"
            print(block, flush=True)
            encoder, status = None, {}
            before = perf_counter()
            try:
                if size:
                    encoder, status = load(size, seed, source)
                load_s = perf_counter()-before
                target = cache / (identity(key, name, status, jobs) + ".json")
                if target.is_file() and not errors:
                    payload = json.loads(target.read_text())
                    summary["cache_hits"] += 1
                else:
                    payload = benchmark(name, encoder, jobs, labels, paths, cache)
                    if errors or payload["errors"]:
                        target = root / target.name
                    _save(target, payload)
                records = payload["records"]
                rows.extend(dict(window=window, model=name, **{k: row[k] for k in
                                 ("person", "day", "experiment", "score")}) for row in records)
                summary["blocks"][block] = dict(status=status, load_s=load_s, cost=payload["cost"],
                                                results=len(records), errors=len(payload["errors"]))
                with (root / "manifest.jsonl").open("a") as log:
                    log.write(json.dumps(dict(block=block, path=str(target.relative_to(args.output))))+"\n")
                summary["completed"] += 1
            except Exception as exc:
                summary["failures"][block] = type(exc).__name__
                with (root / "errors.log").open("a") as log:
                    log.write(f"{block} {exc!r}\n")
                print(f"Falha em {block}: {type(exc).__name__}. Consulte errors.log.", flush=True)
            finally:
                del encoder
            summary["seconds"] = perf_counter()-start
            publish(root, rows, summary)
            print(f"{summary['completed']}/{summary['total']} blocos · "
                  f"{summary['seconds']/60:.1f} min · {root}", flush=True)
    if rows:
        print("Relatório agregado", root / "report.zip")
    if (summary["failures"] or any(q["session_errors"] for q in summary["quality"].values())
            or any(b["errors"] for b in summary["blocks"].values())):
        raise SystemExit(f"Rodada parcial. Confira {root}/summary.json e os registros privados.")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, default=Path("results/wap-index/candidates.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/MI-12-round4"))
    parser.add_argument("--weights", type=Path, help="Diretório com subpastas xtiny, tiny, small e base")
    parser.add_argument("--sizes", nargs="+", choices=SIZES, default=list(SIZES))
    parser.add_argument("--windows", nargs="+", choices=WINDOWS, default=list(WINDOWS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--cap", type=int, default=64, help="Máximo por classe e doador no LOSO")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--random-only", action="store_true", help="Teste sem checkpoints oficiais")
    parser.set_defaults(dataset="MI-12", time_origin="per-window", seed=42)
    args = parser.parse_args(argv)
    if not args.master.is_file():
        parser.error("Confira o índice --master.")
    if any(len(set(v)) != len(v) for v in (args.windows, args.sizes, args.seeds)):
        parser.error("Use janelas, portes e sementes sem repetições.")
    if args.cap < 2 or not all(0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Use --cap >= 2 e sementes inteiras de 0 a 4294967295.")
    jobs = schedule(args.master)
    if len(jobs) < 2:
        parser.error("LOSO exige pelo menos dois participantes.")
    print(f"{len(jobs)} participantes · {sum(map(len, jobs.values()))} dias pareados · "
          f"{len(args.windows)} janelas · {len(list(models(args)))*len(args.windows)} blocos", flush=True)
    if args.plan_only:
        return
    torch.set_num_threads(1)
    with threadpool_limits(limits=1), mne.use_log_level("ERROR"):
        return run(args, jobs)


if __name__ == "__main__":
    main()
