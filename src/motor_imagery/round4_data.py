"""MI-12. Contraste temporal entre pista de classe e marcador de possível controle."""

from .datasets.wap import read_wap
from .round2_data import transform_interval

# 781 é um marco operacional. O início fisiológico da imagética é desconhecido.
WINDOWS = {
    "start250": ("781", 0.25),
    "start0": ("781", 0.0),
    "start500": ("781", 0.5),
    "cue": ("cue", 0.0),
}


def session(master, subject, task, number, window):
    """Extract one second per cue, retaining the cue sample as the trial ID."""
    anchor, offset = WINDOWS[window]
    interval = offset, offset + 1.0
    records = list(read_wap(master, subject, [number], condition=task,
                            interval=interval, anchor=anchor))
    valid, ledger = transform_interval(records, interval, "0.1-75", "average")
    for row in ledger:
        row.update(anchor=anchor, offset_s=offset)
    return valid, ledger
