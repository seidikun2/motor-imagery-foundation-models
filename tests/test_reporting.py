import pandas as pd
import pytest
from PIL import Image

from motor_imagery.reporting import summarize


def row(subject, session, value, **overrides):
    data = dict(dataset="wap", condition="Trn1", protocol="run", model="OAS-TS-LR",
                subject=subject, session=session, balanced_accuracy=value, accuracy=value,
                kappa=2 * value - 1, f1=value, roc_auc=value)
    return {**data, **overrides}


def test_weight_people_equally_and_separate_protocols(tmp_path):
    rows = [
        row("01", 1, 0.6), row("01", 2, 1.0), row("02", 1, 0.4), row("03", 1, 0.9),
        row("02", 3, 0.75, protocol="trial"), row("01", 1, 0.8, model="CSP-LDA"),
        row("03", 1, 0.5, condition="BarTrn1"),
    ]
    summarize(rows, tmp_path, seed=12)
    people = pd.read_csv(tmp_path / "participants.csv", dtype={"subject": str})
    group = pd.read_csv(tmp_path / "group.csv")
    assert len(people) == 6 and len(group) == 4
    first = people[people.n_sessions == 2].iloc[0]
    assert first.subject == "01" and first.balanced_accuracy == pytest.approx(0.8)
    assert "subject" not in group
    aggregate = group[group.n == 3].iloc[0]
    assert aggregate.balanced_accuracy == pytest.approx(0.7)
    assert aggregate.kappa == pytest.approx(0.4)
    assert aggregate.balanced_accuracy_ci_low < 0.7 < aggregate.balanced_accuracy_ci_high
    assert group[group.n == 1].balanced_accuracy_ci_low.isna().all()
    with Image.open(tmp_path / "balanced_accuracy.png") as image:
        assert image.info["dpi"][0] == pytest.approx(300, abs=0.01)
    summarize(rows[::-1], tmp_path / "repeat", seed=12)
    assert (tmp_path / "group.csv").read_bytes() == (tmp_path / "repeat/group.csv").read_bytes()


def test_empty_summary(tmp_path):
    summarize([], tmp_path)
    assert pd.read_csv(tmp_path / "participants.csv").empty
    assert pd.read_csv(tmp_path / "group.csv").empty
    assert not (tmp_path / "balanced_accuracy.png").exists()


def test_duplicate_and_invalid_rows(tmp_path):
    one = row("01", 1, 0.5)
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([one, one], tmp_path)
    with pytest.raises(ValueError, match="finite"):
        summarize([row("01", 1, float("nan"))], tmp_path)
