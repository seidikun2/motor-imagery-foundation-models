import json

import pandas as pd
import pytest

from motor_imagery.round2_stats import summarize


TINY = "Tiny-pretrained-L02-mean"
RANDOM = "Tiny-random-L02-mean"
OAS = "OAS-TS-LR"


def row(person, day, model, score, **changes):
    data = dict(person=person, day=day, phase="late" if day > 1 else "early",
                experiment="Trn1", protocol="run", window="early_cue", band="5-35",
                reference="original", model=model, score=score)
    return {**data, **changes}


def test_paired_days_before_subject_means(tmp_path):
    rows = [
        row(1, 1, TINY, .7), row(1, 2, TINY, .9), row(2, 1, TINY, .4),
        row(1, 1, RANDOM, .5), row(2, 1, RANDOM, .6), row(1, 2, OAS, .3),
        row(1, 2, "Tiny-random-L02-flat", .5), row(2, 1, OAS, .3, protocol="trial"),
        row(2, 1, OAS, .2, window="late_cue"), row(2, 1, OAS, .1, experiment="BarTrn1"),
    ]
    report = summarize(rows, tmp_path)
    json.dumps(report, allow_nan=False)
    tiny, = [r for r in report["group"] if r["model"] == TINY]
    assert tiny["score"] == pytest.approx(.6)
    assert tiny["n"] == 2 and tiny["n_days"] == 3 and tiny["ci_low"] is None
    paired = {r["comparator"]: r for r in report["paired_differences"]}
    assert paired[RANDOM]["score"] == pytest.approx(0)
    assert paired[RANDOM]["n_days"] == 2
    assert paired[OAS]["score"] == pytest.approx(.6)
    assert paired[OAS]["n"] == 1
    assert set(paired) == {RANDOM, OAS}
    stats = pd.read_csv(tmp_path / "paired_differences.csv")
    assert set(stats.phase) == {"early", "late", "global"}
    assert "person" not in stats and "person" not in tiny
    assert "late_cue" in set(pd.read_csv(tmp_path / "participants.csv").window)
    assert all(r["window"] == "early_cue" for r in report["group"])


def test_bootstrap_resamples_participants_reproducibly(tmp_path):
    rows = [row(i, day, TINY, i / 10) for i in range(1, 10) for day in (1, 2)]
    report = summarize(rows, tmp_path, 15)
    assert report == summarize(rows[::-1], tmp_path / "again", 15)
    tiny, = report["group"]
    assert .1 <= tiny["ci_low"] < .5 < tiny["ci_high"] <= .9
    assert report["paired_differences"] == []


def test_empty_and_invalid(tmp_path):
    assert summarize([], tmp_path) == {"group": [], "paired_differences": []}
    assert pd.read_csv(tmp_path / "paired_participants.csv").empty
    one = row(1, 1, TINY, .4)
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([one, one], tmp_path)
    with pytest.raises(ValueError, match="accuracy"):
        summarize([row(1, 1, OAS, float("nan"))], tmp_path)
