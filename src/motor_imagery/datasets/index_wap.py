"""Cria um inventário WAP local diretamente dos GDF, sem usar o master antigo."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from .gdf import inspect_gdf
from .wap import canonical_condition, protocol

_FOLDER = re.compile(r"(?P<subject>.+?)\s+(?P<month>\d{4}-(?:0[1-9]|1[0-2]))")
_TASK = re.compile(r"(?<![a-z])(?:bar[ _-]*)?trn?[ _-]*[1-9]\d*(?![a-z0-9])", re.I)
_DATE = re.compile(r"(?<!\d)(20\d\d)[-_.]?(\d\d)[-_.]?(\d\d)(?!\d)")
_PREFIX = re.compile(r"^(?P<number>\d+)(?P<code>[^\W\d_]+)_")
_COLUMNS = ("subject", "type", "full_date", "recording_id", "gdf_file", "original_condition")


def _identify(relative, header_date):
    """Não converter um mês, número de run ou mtime em data de sessão."""
    folders = [m for name in relative.parts[:-1] if (m := _FOLDER.fullmatch(name.strip()))]
    subject = folders[0]["subject"].strip() if len(folders) == 1 else ""
    tasks = set()
    for token in _TASK.findall(relative.with_suffix("").as_posix()):
        prefix = "Bar" if token.lower().startswith("bar") else ""
        prefix += "Trn" if "trn" in token.lower() else "Tr"
        tasks.add(prefix + re.search(r"\d+$", token)[0])
    reasons = []
    prefix = _PREFIX.match(relative.name)
    if prefix and subject and prefix["code"].casefold() != subject.casefold():
        reasons.append("subject_conflict")
    dates = {header_date} if header_date else set()
    if subject and re.fullmatch(r"[0-9]{1,2}", relative.parent.name):
        try:
            dates.add(date.fromisoformat(f"{folders[0]['month']}-{int(relative.parent.name):02}").isoformat())
        except ValueError:
            reasons.append("invalid_folder_date")
    for match in _DATE.finditer(relative.stem):
        try:
            dates.add(date(*map(int, match.groups())).isoformat())
        except ValueError:
            reasons.append("invalid_filename_date")
    day = next(iter(dates)) if len(dates) == 1 else ""
    if not subject:
        reasons.append("unknown_subject")
    if len(tasks) != 1:
        reasons.append("ambiguous_task" if tasks else "unknown_task")
    if not dates:
        reasons.append("missing_day")
    elif not day or (subject and not day.startswith(folders[0]["month"])):
        reasons.append("date_conflict")
    return subject, next(iter(tasks)) if len(tasks) == 1 else "", day, reasons


def scan(root, output):
    root = Path(root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() == ".gdf" and p.is_file())
    if not paths:
        raise ValueError("Nenhum GDF encontrado")
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    reasons, conditions, channels, frequencies = Counter(), Counter(), Counter(), Counter()
    seen, people = set(), set()
    sessions = Counter()
    task_people = defaultdict(set)
    observed_tasks, events = Counter(), Counter()
    lr_files = 0
    pending = output / "candidates.partial.csv"
    with (output / "inventory.jsonl").open("x") as log, pending.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_COLUMNS)
        writer.writeheader()
        for i, path in enumerate(paths, 1):
            relative = path.relative_to(root)
            prefix = _PREFIX.match(relative.name)
            record = {"relative": str(relative), "file_number": prefix["number"] if prefix else None}
            subject, task, day, problems = _identify(relative, "")
            if task:
                observed_tasks[task] += 1
            try:
                stat = path.stat()
                inode = stat.st_dev, stat.st_ino
                if path.is_symlink() or not path.resolve().is_relative_to(root):
                    problems.append("symbolic_link")
                elif inode in seen:
                    problems.append("duplicate_file")
                else:
                    seen.add(inode)
                    info = inspect_gdf(path)
                    record.update(info)
                    events.update(info["events"])
                    channels[info["n_eeg"]] += 1
                    frequencies[info["sfreq"]] += 1
                    subject, task, day, problems = _identify(relative, info["date"])
                    original = task
                    task = canonical_condition(original)
                    record.update(protocol(task))
                    # Uma gravação por arquivo, a conferir antes de interpretar como run.
                    file_id = hashlib.sha256(relative.as_posix().encode()).hexdigest()[:20]
                    row = dict(subject=subject, type=task, full_date=day,
                               recording_id=file_id, gdf_file=str(path), original_condition=original)
                    record.update(row)
                    if not info["n_eeg"]:
                        problems.append("no_eeg")
                    if not (info["left"] or info["right"]):
                        problems.append("no_lr_events")
                    else:
                        lr_files += 1
            except (OSError, ValueError, RuntimeError, TypeError, IndexError, KeyError,
                    OverflowError, AssertionError, EOFError, NotImplementedError) as exc:
                problems.append("read_error")
                record["error"] = f"{type(exc).__name__}: {exc}"
            if not problems:
                writer.writerow(row)
                people.add(subject)
                task_people[task].add(subject)
                conditions[task] += 1
                sessions[subject, task, day] += 1
            reasons.update(problems)
            record["issues"] = problems
            log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            if i % 100 == 0:
                print(f"{i}/{len(paths)} GDF", flush=True)

    summary = dict(files=len(paths), candidates=sum(conditions.values()), subjects=len(people),
                   files_with_lr_events=lr_files, observed_tasks=dict(observed_tasks),
                   conditions=dict(conditions), subjects_per_condition={k: len(v) for k, v in task_people.items()},
                   sessions=len(sessions), single_file_sessions=sum(n == 1 for n in sessions.values()),
                   issues=dict(reasons), events=dict(events),
                   eeg_counts=dict(channels), sampling_hz=dict(frequencies))
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    pending.rename(output / "candidates.csv")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/wap-index"))
    args = parser.parse_args()
    try:
        summary = scan(args.root, args.output)
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        parser.error(str(exc))
    except FileExistsError:
        parser.error("Use --output com um diretório novo para preservar a auditoria anterior")
    print(json.dumps(summary, indent=2))
    if not summary["candidates"]:
        raise SystemExit("Nenhum candidato. Confira os eventos, datas e nomes em inventory.jsonl.")


if __name__ == "__main__":
    main()
