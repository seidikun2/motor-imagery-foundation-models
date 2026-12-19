import pandas as pd
import pytest

from motor_imagery.round3_stats import summarize


def row(person, day, repeat, score, model="Tiny-pretrained-L03-flat"):
    return dict(person=person, day=day, repeat=repeat, score=score,
                model=model, size="2", experiment="transfer", window="onset")


def test_paired_subsets_before_day_and_person_averaging(tmp_path):
    rows = [
        row(1, 1, 0, 1), row(1, 1, 1, 0), row(1, 2, 0, 1), row(2, 1, 0, 0),
        row(1, 1, 1, .2, "OAS-TS-LR"), row(1, 2, 1, .9, "OAS-TS-LR"),
        row(2, 1, 0, .1, "Tiny-random-L03-flat"),
    ]
    summarize(rows, tmp_path)
    group = pd.read_csv(tmp_path / "group.csv")
    tiny = group[group.model == "Tiny-pretrained-L03-flat"].iloc[0]
    assert (tiny.n, tiny.n_days, tiny.n_repeats, tiny.score) == (2, 3, 4, .375)
    assert pd.isna(tiny.ci_low)
    paired = pd.read_csv(tmp_path / "paired.csv").set_index("comparator")
    assert paired.score.to_dict() == {"OAS-TS-LR": -.2, "Tiny-random-L03-flat": -.1}
    assert "person" not in paired and "person" not in group
    assert "person" in pd.read_csv(tmp_path / "participants.csv")


def test_bootstrap_and_absent_controls(tmp_path):
    rows = [row(i, 1, 0, .75) for i in range(3)]
    summarize(rows, tmp_path)
    tiny = pd.read_csv(tmp_path / "group.csv").iloc[0]
    assert tiny.ci_low == tiny.ci_high == .75
    assert pd.read_csv(tmp_path / "paired.csv").empty
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows + rows, tmp_path)
    with pytest.raises(ValueError, match="accuracy"):
        summarize([row(1, 1, 0, float("nan"))], tmp_path)
