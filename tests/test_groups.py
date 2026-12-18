import numpy as np
import pytest

from motor_imagery.datasets.groups import intra_session_splits


def key(trial, run="A"):
    return ("synthetic", "S01", "horizontal", 1, run, trial)


def check_splits(keys, labels, folds):
    tested = []
    for train, test in folds:
        assert sorted([*train, *test]) == list(range(len(keys)))
        assert {keys[i] for i in train}.isdisjoint(keys[i] for i in test)
        assert set(labels[train]) == set(labels[test]) == {0, 1}
        tested.extend(test)
    assert sorted(tested) == list(range(len(keys)))


def test_leave_one_run_out_keeps_all_runs_even_above_fallback_limit():
    keys = [key(i, run) for run in "ABC" for i in (0, 1, 0)]
    labels = np.array([k[-1] for k in keys])
    folds = intra_session_splits(keys, labels, max_folds=2)
    check_splits(keys, labels, folds)
    assert len(folds) == 3
    for train, test in folds:
        assert len({keys[i][4] for i in test}) == 1
        assert {keys[i][4] for i in train}.isdisjoint(keys[i][4] for i in test)


def test_stratification_ignores_window_count():
    trials = [key(i) for i in range(8)]
    keys = trials + [key(0)] * 15 + [key(1)] * 3
    labels = np.array([k[-1] % 2 for k in keys])
    folds = intra_session_splits(keys, labels, seed=7)
    check_splits(keys, labels, folds)
    assert len(folds) == 4
    reference = intra_session_splits(trials, labels[:8], seed=7)
    for (_, test), (_, original) in zip(folds, reference, strict=True):
        assert {keys[i] for i in test} == {trials[i] for i in original}
    assert len(intra_session_splits(keys, labels, max_folds=2)) == 2


def test_monoclass_runs_make_fallback_explicit():
    keys = [key(i, run) for run in "AB" for i in range(2)]
    labels = np.array([0, 0, 1, 1])
    with pytest.warns(UserWarning, match="splitting by trial"):
        check_splits(keys, labels, intra_session_splits(keys, labels))


@pytest.mark.parametrize("keys, labels, message", [
    ([], [], "binary label"),
    ([key(0)], [0, 1], "binary label"),
    ([key(0)], [2], "binary label"),
    ([key(0), key(0)], [0, 1], "Conflicting"),
    ([key(0)] * 5 + [key(1)] * 5, [0] * 5 + [1] * 5, "distinct trials"),
    ([key(0), key(1)], [1, 1], "distinct trials"),
    ([key(np.nan)], [0], "Trial.key"),
    ([(0, 1)], [0], "Trial.key"),
    ([key(0), (*key(1)[:3], 2, "A", 1)], [0, 1], "session"),
])
def test_invalid_input(keys, labels, message):
    with pytest.raises(ValueError, match=message):
        intra_session_splits(keys, labels)


def test_invalid_fold_limit():
    with pytest.raises(ValueError, match="max_folds"):
        intra_session_splits([key(0)], [0], max_folds=1)
