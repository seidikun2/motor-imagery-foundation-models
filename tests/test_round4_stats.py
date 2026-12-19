import numpy as np
import pandas as pd
import pytest

from motor_imagery.round4_stats import summarize


def row(person, day, model, score, window="cue"):
    return dict(person=person, day=day, model=model, score=score, window=window, experiment="LOSO")


def test_complete_seed_sets_and_paired_days(tmp_path):
    rows = [
        row(1, 1, "tiny-pretrained", .9), row(1, 1, "tiny-random-1", .4),
        row(1, 1, "tiny-random-2", .6), row(1, 1, "OAS-TS-LR", .8),
        row(1, 2, "tiny-pretrained", .5), row(1, 2, "tiny-random-1", .1),
        row(1, 2, "tiny-random-2", .5), row(1, 2, "small-pretrained", .7),
        row(2, 1, "tiny-pretrained", .2), row(2, 1, "tiny-random-1", .2),
        row(2, 1, "tiny-random-2", .4), row(2, 2, "tiny-pretrained", 1.0),
        row(2, 2, "tiny-random-1", .0), row(2, 2, "tiny-random-2", .3, "start250"),
    ]
    summarize(rows, tmp_path, [1, 2])
    group = pd.read_csv(tmp_path / "group.csv")
    assert "person" not in group
    assert "person" in pd.read_csv(tmp_path / "participants.csv")
    assert set(group[group.window == "start250"].model) == {"tiny-random-2"}
    models = group[group.window == "cue"].set_index("model")
    assert models.loc["tiny-random-1", "n_days"] == 4
    mean = models.loc["tiny-random-mean"]
    assert (mean.n, mean.n_days) == (2, 3)
    assert mean.score == pytest.approx(.35)
    assert mean.seed_sd == pytest.approx(np.std([.225, .475], ddof=1))
    pairs = pd.read_csv(tmp_path / "paired.csv").set_index("comparator")
    assert "person" not in pairs
    assert pairs.score.to_dict() == pytest.approx({
        "tiny-random-mean": .1, "OAS-TS-LR": .1, "tiny-pretrained": .2,
    })
    assert pairs.loc["tiny-random-mean", "n_days"] == 3
    assert pairs.ci_low.isna().all()


def test_missing_pairs_and_bootstrap(tmp_path):
    summarize([], tmp_path, [])
    assert pd.read_csv(tmp_path / "group.csv").empty
    rows = [row(i, 1, "base-pretrained", .8) for i in range(3)]
    rows.append(row(2, 2, "tiny-pretrained", .9))
    summarize(rows, tmp_path, [42])
    assert pd.read_csv(tmp_path / "paired.csv").empty
    base = pd.read_csv(tmp_path / "group.csv").set_index("model").loc["base-pretrained"]
    assert base.ci_low == base.ci_high == pytest.approx(.8)
    with pytest.raises(ValueError, match="Duplicate model"):
        summarize(rows + rows, tmp_path, [42])
    with pytest.raises(ValueError, match="Duplicate random"):
        summarize(rows, tmp_path, [42, 42])
    with pytest.raises(ValueError, match="accuracy"):
        summarize([row(1, 1, "tiny-pretrained", float("nan"))], tmp_path, [42])
