"""MI-12 · transferência longitudinal e tamanho do treino em dias de desenvolvimento."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import mne
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .baselines import make_models
from .benchmark import _save
from .pilot import TASKS, compare, plan
from .round2 import batch, configuration, fingerprints, initialize, read_days
from .round2_data import WINDOWS

SIZES = (1, 2, 5, 10, 20, 40)
INTERVALS = ("onset", "pre", "late")
PROBES = ("Tiny-pretrained-L03-flat", "Tiny-random-L03-flat")


def schedule(master):
    pairs = plan(master, float("inf"))
    return {
        person: [dict(day=i, date=date, sessions=sessions)
                 for i, (date, sessions) in enumerate(days[:len(days)*4//5], 1)]
        for person, days in pairs.items() if len(days) >= 2
    }


def subsets(y, repeats, seed):
    """Nested stratified subsets within a repeat, with a fixed external test."""
    for repeat in range(repeats):
        rng = np.random.default_rng([seed, repeat])
        pools = [rng.permutation(np.flatnonzero(y == c)) for c in (0, 1)]
        for size in SIZES:
            if size > min(map(len, pools)):
                break
            yield repeat, size, np.sort(np.concatenate([p[:size] for p in pools]))


def calibration(train, test, repeats, seed):
    y, z = train["y"], test["y"]
    if set(train["keys"]) & set(test["keys"]):
        raise ValueError("Trial overlap")
    models = make_models(200, seed)
    probes = {name: models[name] for name in ("OAS-TS-LR", "PSD-LR")}
    for name in PROBES:
        if name in train["data"] and name in test["data"]:
            probes[name] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    for repeat, size, idx in subsets(y, repeats, seed):
        result = dict(size=str(size), repeat=repeat, train_indices=idx.tolist(),
                      scores={}, errors={}, predictions={}, seconds={})
        for name, model in probes.items():
            key = name if name in PROBES else "EEG"
            start = perf_counter()
            try:
                pred = model.fit(train["data"][key][idx], y[idx]).predict(test["data"][key])
                result["scores"][name] = float(balanced_accuracy_score(z, pred))
                result["predictions"][name] = pred.tolist()
            except Exception as exc:
                result["errors"][name] = f"{type(exc).__name__}: {exc}"
            result["seconds"][name] = perf_counter() - start
        yield result


def process(days, load, index, window, repeats, seed):
    start = perf_counter()
    current, _ = load(index)
    sources = [("Trn_to_Bar", index, "BarTrn1")]
    if index:
        sources.extend([("First_to_Trn", 0, "Trn1"), ("Previous_to_Trn", index-1, "Trn1")])
    entries, audits = [], {}
    for experiment, origin, target in sources:
        previous, audits[str(origin)] = load(origin)
        train, test = previous.get("Trn1"), current.get(target)
        meta = dict(experiment=experiment, train_day=days[origin]["day"])
        if train is None or test is None:
            entries.append(dict(**meta, skip="missing_session"))
        elif min(np.bincount(train["y"], minlength=2)) < 2 or len(set(test["y"])) < 2:
            entries.append(dict(**meta, skip="insufficient_classes"))
        else:
            result = compare(train, test, seed)
            entries.append(dict(**meta, size="full", repeat=0, **result))
            if target == "BarTrn1" and window == "onset":
                entries.extend(dict(**meta, **row) for row in calibration(train, test, repeats, seed))
    return dict(entries=entries, audits=audits, seconds=perf_counter()-start)


def loader(master, person, days, window, encoders):
    @lru_cache(maxsize=3)
    def load(index):
        day = days[index]
        raw = read_days(master, person, [day], window)
        data, audit = {}, {}
        for task in TASKS:
            records = raw[day["day"], task]
            info = audit[task] = {}
            if isinstance(records, str):
                info["error"] = records
                continue
            try:
                item = batch(records, (window, "0.1-75", "average"), encoders, info)
                if item:
                    item["data"] = {k: v for k, v in item["data"].items()
                                    if k in ("EEG", "QC-only", *PROBES) or k.endswith("-L12-global")}
                    data[task] = item
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                info["error"] = f"{type(exc).__name__}: {exc}"
        return data, audit
    return load


def collect(payload, rows, counts, person, day, window):
    for audit in payload["audits"][str(day-1)].values():
        counts["session_errors"] += int("error" in audit)
        counts["encoder_errors"] += len(audit.get("embedding_errors", {}))
        for trial in audit.get("ledger", []):
            if trial["exclusions"]:
                counts["excluded"] += 1
                counts.update(trial["exclusions"])
            else:
                counts["included"] += 1
                counts["interpolated"] += int(bool(trial["interpolated"]))
                counts["possible_feedback"] += int(trial["feedback_overlap"] is True)
    for result in payload["entries"]:
        if "skip" in result:
            counts[result["skip"]] += 1
            continue
        counts["model_errors"] += len(result["errors"])
        for name, score in result["scores"].items():
            rows.append(dict(person=person, day=day, window=window, experiment=result["experiment"],
                             size=result["size"], repeat=result["repeat"], model=name, score=score))


def failed(payload):
    return any(r.get("errors") for r in payload["entries"]) or any(
        "error" in audit or audit.get("embedding_errors")
        for pair in payload["audits"].values() for audit in pair.values()
    )


def report(root, rows, summary):
    from .plot_round3 import plot
    from .round3_stats import summarize

    _save(root / "summary.json", summary)
    summarize(rows, root, summary["config"]["seed"])
    plot(root)
    with ZipFile(root / "report.tmp", "w", compression=ZIP_DEFLATED) as archive:
        for name in ("summary.json", "group.csv", "paired.csv", "MI-12.png", "MI-12.pdf", "MI-12.svg"):
            archive.write(root / name, name)
    (root / "report.tmp").replace(root / "report.zip")
    print("Relatório agregado", root / "report.zip", flush=True)


def run(args, jobs, models, status):
    start = perf_counter()
    config = configuration(args, status)
    config.pop("permutations")
    config.update(windows={k: WINDOWS[k] for k in INTERVALS}, bands=["0.1-75"],
                  references=["average"], repeats=args.repeats, sizes=SIZES)
    print("Verificando os arquivos de desenvolvimento...", flush=True)
    hashes = fingerprints(args.master, jobs)
    if not any(any(items) for items in hashes.values()):
        raise SystemExit("Nenhuma gravação acessível. Confira o disco e os caminhos no índice.")
    cache = args.output / "cache"
    cache.mkdir(parents=True, mode=0o700, exist_ok=True)
    root = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root.mkdir(mode=0o700)
    _save(root / "plan.json", dict(config=config, jobs=list(jobs.values())))
    rows, quality = [], {}
    total = sum(map(len, jobs.values())) * len(INTERVALS)
    hits = done = 0
    with (root / "manifest.jsonl").open("x") as log:
        for window in INTERVALS:
            counts = quality[window] = Counter()
            for person, (subject, days) in enumerate(jobs.items(), 1):
                load = loader(args.master, subject, days, window, models)
                for index, day in enumerate(days):
                    seed = int(np.random.SeedSequence([args.seed, person, index]).generate_state(1)[0])
                    key = json.dumps([config, person, days, hashes[subject], window, index], sort_keys=True)
                    target = cache / (hashlib.sha256(key.encode()).hexdigest() + ".json")
                    if target.is_file():
                        payload = json.loads(target.read_text())
                        hits += 1
                    else:
                        payload = process(days, load, index, window, args.repeats, seed)
                        if failed(payload):
                            target = target.with_name(f"{target.stem}-{root.name}.json")
                        _save(target, payload)
                    collect(payload, rows, counts, person, day["day"], window)
                    log.write(json.dumps(dict(person=person, day=day["day"], window=window,
                                              seed=seed, cache=target.name)) + "\n")
                    log.flush()
                    done += 1
                    print(f"{done}/{total} · {window} · P{person:02} · dia {index+1} · "
                          f"{hits} reutilizados · {(perf_counter()-start)/60:.1f} min", flush=True)
                load.cache_clear()
            print(window, dict(counts), flush=True)
            if rows:
                summary = dict(config=config, people_planned=len(jobs), blocks=done, total=total,
                               cache_hits=hits, quality=quality, seconds=perf_counter()-start)
                report(root, rows, summary)
    if not rows:
        raise SystemExit(f"Nenhum resultado válido. Confira {root}/manifest.jsonl e o cache privado.")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, default=Path("results/wap-index/candidates.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/MI-12-round3"))
    parser.add_argument("--tiny", default="hub", help="hub, pasta local ou random para teste")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--plan-only", action="store_true")
    parser.set_defaults(dataset="MI-12", time_origin="annotation", seed=42, permutations=0)
    args = parser.parse_args(argv)
    if args.repeats < 1 or not args.master.is_file():
        parser.error("Confira o índice --master e o número positivo de repetições.")
    jobs = schedule(args.master)
    if not jobs:
        parser.error("Nenhum dia de desenvolvimento disponível.")
    print(f"{len(jobs)} participantes · {sum(map(len, jobs.values()))} dias pareados · "
          f"{len(INTERVALS)} janelas", flush=True)
    if args.plan_only:
        return
    torch.set_num_threads(1)
    with threadpool_limits(limits=1), mne.use_log_level("ERROR"):
        models, status = initialize(args.tiny, args.seed)
        run(args, jobs, models, status)


if __name__ == "__main__":
    main()
