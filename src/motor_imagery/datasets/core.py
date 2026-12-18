"""Common trial contract. EEG samples are in volts, times in seconds."""

from dataclasses import dataclass, field

import mne
import numpy as np


@dataclass
class Trial:
    dataset: str
    subject: str
    session: int
    run: str
    trial: int
    condition: str
    event: int
    label: int | None
    data: np.ndarray | None
    info: mne.Info
    tmin: float
    time_origin: str
    exclusions: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)

    @property
    def key(self):
        return (self.dataset, self.subject, self.condition, self.session, self.run, self.trial)

    def validate(self):
        """Check structure independently of the source file format."""
        if self.label not in (0, 1) and not self.exclusions:
            raise ValueError("Missing binary label")
        if not np.isfinite(self.tmin) or not np.isfinite(self.info["sfreq"]) or self.info["sfreq"] <= 0:
            raise ValueError("Invalid acquisition clock")
        if self.data is None:
            if not self.exclusions:
                raise ValueError("Missing samples without exclusion reason")
        elif self.data.ndim != 2 or self.data.shape[0] != self.info["nchan"] or not self.data.size:
            raise ValueError("Expected nonempty channels × time")
        elif not self.exclusions and not np.isfinite(self.data).all():
            raise ValueError("Non-finite samples in included trial")


def validated(trials):
    """Stream unique trials without accumulating EEG in memory."""
    seen = set()
    for trial in trials:
        trial.validate()
        if trial.key in seen:
            raise ValueError("Duplicate trial key")
        seen.add(trial.key)
        yield trial
    if not seen:
        raise ValueError("No matching trials")
