"""Piloto WAP pareado com controle de qualidade e comparação de modelos."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import mne
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .baselines import make_models
from .benchmark import _config, _save
from .datasets.core import validated
from .datasets.groups import intra_session_splits
from .datasets.wap import WAP_CHANNELS, _session_rows, read_wap, wap_inventory
from .preprocessing import Preprocessing, prepare

TASKS = ("Trn1", "BarTrn1")
CHANNELS = tuple(c for c in WAP_CHANNELS if c not in {"FCP1h", "FCP2h"})
PROFILE = Preprocessing(window_s=(.25, 1.25), bandpass_hz=(5, 35), sampling_hz=200,
                        bad_channels="interpolate")


def plan(master, days):
    wap_inventory(master, TASKS)  # Check physical file reuse across selected conditions.
    pairs = defaultdict(dict)
    for (person, task, session), rows in _session_rows(master, TASKS):
        date = datetime.fromisoformat(rows[0][1]["full_date"]).date()
        pairs[person, date][task] = session
    jobs = defaultdict(list)
    for (person, date), mapping in sorted(pairs.items()):
        if len(mapping) == 2 and len(jobs[person]) < days:
            jobs[person].append((date.isoformat(), mapping))
    return jobs


def clean(t):
    if t.exclusions:
        return t
    if tuple(t.info.ch_names) != WAP_CHANNELS:
        return replace(t, exclusions=("unexpected_montage",))
    picks = [t.info.ch_names.index(c) for c in CHANNELS]
    info = mne.pick_info(t.info, picks)
    x = t.data[picks]
    # Detect constants before the IIR can turn roundoff into apparent activity.
    bads = set(info["bads"]) | {c for c, v in zip(CHANNELS, np.ptp(x, axis=1)) if v == 0}
    if len(bads) > 2:
        return replace(t, exclusions=("too_many_bad_channels",))
    info["bads"] = sorted(bads)
    return prepare(replace(t, data=x, info=info), PROFILE)


def session(master, person, task, number, encoders, audit):
    records = read_wap(master, person, [number], condition=task, interval=PROFILE.window_s)
    trials, ledger = [], []
    audit.update(ledger=ledger, embedding_errors={})
    for raw in validated(records):
        t = clean(raw)
        fixed = t.metadata.get("interpolated_channels", [])
        ledger.append(dict(next_781_s=t.metadata.get("next_781_s"), run=t.run, sample=t.trial, label=t.label, exclusions=t.exclusions,
                           interpolated=fixed, original_condition=t.metadata.get("original_condition")))
        if not t.exclusions:
            trials.append(t)
    if not trials:
        raise ValueError("No valid trials")
    x = np.stack([t.data for t in trials])
    if x.shape[1:] != (14, 200):
        raise ValueError("Unexpected grid")
    data = {"EEG": x, "QC-only": np.asarray([
        [c in t.metadata["interpolated_channels"] for c in CHANNELS] for t in trials
    ], dtype=float)}
    for name, encoder in encoders.items():
        try:
            from .tiny import features
            data[name] = features(encoder, x, trials[0].info)
        except Exception as exc:
            audit["embedding_errors"][name] = str(exc)
    return dict(data=data, y=np.array([t.label for t in trials]), keys=[t.key for t in trials])


def compare(train, test, seed):
    """Same sample indices across all estimators. Holdout sets are never fitted."""
    y, z = train["y"], test["y"]
    if min(np.bincount(y, minlength=2)) < 2 or len(set(z)) < 2:
        raise ValueError("Insufficient classes")
    if train is test:
        splits = intra_session_splits(train["keys"], y, seed=seed)
        runs = np.array([key[4] for key in train["keys"]])
        mode = "run" if all(set(runs[a]).isdisjoint(runs[b]) for a,b in splits) else "trial"
    else:
        if set(train["keys"]) & set(test["keys"]):
            raise ValueError("Trial overlap")
        splits, mode = [(np.arange(len(y)), np.arange(len(z)))], "holdout"
    models = make_models(200, seed)
    inputs = {name: "EEG" for name in models}
    for name in sorted((train["data"].keys() & test["data"].keys()) - {"EEG"}):
        models[name] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
        inputs[name] = name
    models["PSD-permuted"] = models["PSD-LR"]
    inputs["PSD-permuted"] = "EEG"
    result = dict(protocol=mode, splits=[(a.tolist(), b.tolist()) for a,b in splits],
                  truth=z.tolist(), scores={}, errors={}, predictions={}, seconds={})
    for name, estimator in models.items():
        start = perf_counter()
        rng = np.random.default_rng(seed)
        try:
            pred = np.empty_like(z)
            for a, b in splits:
                labels = rng.permutation(y[a]) if name == "PSD-permuted" else y[a]
                model = clone(estimator).fit(train["data"][inputs[name]][a], labels)
                pred[b] = model.predict(test["data"][inputs[name]][b])
            result["scores"][name] = float(balanced_accuracy_score(z, pred))
            result["predictions"][name] = pred.tolist()
        except Exception as exc:
            result["errors"][name] = f"{type(exc).__name__}: {exc}"
        result["seconds"][name] = perf_counter() - start
    return result


def summarize(results):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in results:
        if "scores" in row:
            group = groups[row["test"] + "/" + row["protocol"]]
            for name, score in row["scores"].items():
                group[name][row["person"]].append(score)
    out = {}
    for key, group in groups.items():
        out[key] = {}
        for name, by_person in group.items():
            means = [np.mean(v) for v in by_person.values()]
            out[key][name] = dict(n_people=len(means), n_tests=sum(map(len, by_person.values())),
                                  balanced_accuracy=round(float(np.mean(means)), 5))
    return out


def paired_deltas(results):
    """Within-person contrasts on identical successful tests only."""
    differences = defaultdict(lambda: defaultdict(list))
    for row in results:
        scores = row.get("scores", {})
        if "Tiny-pretrained" not in scores:
            continue
        for other in ("Tiny-random", "OAS-TS-LR", "PSD-LR"):
            if other in scores:
                key = f"{row['test']}/{row['protocol']}/Tiny-pretrained minus {other}"
                differences[key][row["person"]].append(scores["Tiny-pretrained"] - scores[other])
    return {key: dict(n_people=len(values), n_tests=sum(map(len, values.values())),
                      difference=float(np.mean([np.mean(v) for v in values.values()])))
            for key, values in differences.items()}


def run(args, encoders, status):
    jobs = plan(args.master, args.days)
    if not jobs:
        raise ValueError("Nenhum dia pareado encontrado")
    root = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root.mkdir(mode=0o700, parents=True)
    config = _config(args, PROFILE)
    config.update(days=args.days, channels=CHANNELS, encoders=status)
    _save(root / "config.json", config)
    results, counts = [], defaultdict(Counter)
    start = perf_counter()
    for i, (person, pairs) in enumerate(jobs.items(), 1):
        first = None
        for day, (date, mapping) in enumerate(pairs, 1):
            batch, log = {}, {}
            for task in TASKS:
                audit = log[task] = dict(session=mapping[task])
                count = counts[task]
                count["scheduled"] += 1
                try:
                    batch[task] = session(args.master, person, task, mapping[task], encoders, audit)
                    audit["keys"] = batch[task]["keys"]
                    count["embedding_errors"] += len(audit["embedding_errors"])
                except Exception as exc:
                    audit["error"] = f"{type(exc).__name__}: {exc}"
                    count["failed_sessions"] += 1
                for item in audit.get("ledger", []):
                    marker = item["next_781_s"]
                    if marker is None or marker > 3:
                        count["no_781_within_3s"] += 1
                    elif marker < PROFILE.window_s[1] - .00025:
                        count["781_before_window_end"] += 1
                    if item["exclusions"]:
                        count["excluded"] += 1
                        count.update(item["exclusions"])
                    else:
                        count["right" if item["label"] else "left"] += 1
                        count["interpolated_trials"] += int(bool(item["interpolated"]))
            trn, bar = (batch.get(t) for t in TASKS)
            if day == 1:
                first = trn
            tests = [("Trn1", trn, trn), ("BarTrn1", bar, bar), ("Trn_to_Bar", trn, bar)]
            if day > 1:
                tests.append(("Trn_first_to_later", first, trn))
            daily = []
            for name, train, test in tests:
                row = dict(person=i, day=day, test=name)
                if train is None or test is None:
                    row["error"] = "Session unavailable"
                else:
                    try:
                        row.update(compare(train, test, args.seed))
                    except Exception as exc:
                        row["error"] = f"{type(exc).__name__}: {exc}"
                daily.append(row)
            results.extend(daily)
            _save(root / f"P{i:03}-D{day:03}.json", dict(date=date, sessions=log, tests=daily))
            print(f"Participante {i}/{len(jobs)}, dia {day}/{len(pairs)}", flush=True)
    summary = dict(config=config, people=len(jobs), paired_days=sum(map(len, jobs.values())),
                   quality=dict(counts), tests=len(results), skipped=sum("error" in r for r in results),
                   model_failures=dict(Counter(k for r in results for k in r.get("errors", {}))),
                   group=summarize(results), paired_deltas=paired_deltas(results), seconds=perf_counter()-start)
    _save(root / "summary.json", summary)
    for group, models in summary["group"].items():
        print(group, "  ".join(f"{k} {v['balanced_accuracy']:.1%}" for k, v in models.items()))
    print("Resumo agregado", root / "summary.json")
    print("Comparações omitidas", summary["skipped"], "Falhas por modelo", summary["model_failures"])
    if not summary["group"]:
        raise SystemExit("Nenhuma comparação completa. Consulte os registros privados.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, default=Path("results/wap-index/candidates.csv"))
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("results/wap-pilot"))
    parser.add_argument("--tiny", default="hub", help="hub, random ou pasta de pesos local")
    parser.add_argument("--seed", type=int, default=42)
    parser.set_defaults(dataset="wap", time_origin="annotation")
    args = parser.parse_args()
    if args.days < 1:
        parser.error("--days deve ser positivo")
    with threadpool_limits(limits=1), mne.use_log_level("ERROR"):
        try:
            from .tiny import load_tiny
            encoders, status = load_tiny(args.tiny, args.seed)
        except Exception as exc:
            encoders, status = {}, {"error": type(exc).__name__}
        print("Encoders disponíveis", list(encoders), status, flush=True)
        run(args, encoders, status)


if __name__ == "__main__":
    main()
