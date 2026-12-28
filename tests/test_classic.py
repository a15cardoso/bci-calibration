"""Tests for the classic models, with made-up people (fast)."""
import numpy as np
import pandas as pd
import pytest

import run_classic
from config import CALIBRATION_RUNS, TEST_RUNS


def fake_load(person, signal=1.5):
    """240 fake trials. Left trials are stronger at one channel, right trials at another."""
    rng = np.random.default_rng(person)
    # As long as real trials (641 samples). With very short noise, OAS erases the signal.
    X = rng.normal(size=(240, 27, 641)).astype(np.float32)
    y = np.tile(["left_hand", "right_hand"], 120)
    X[y == "left_hand", 3] *= signal               # position 3 = C3
    X[y == "right_hand", 5] *= signal              # position 5 = C4
    meta = pd.DataFrame({"subject": person, "run": np.repeat(CALIBRATION_RUNS + TEST_RUNS, 40)})
    return X, y, meta


@pytest.fixture(scope="module")
def training():
    return run_classic.prepare_training([1, 2, 3], load=fake_load)


def test_learns_an_easy_signal_and_fills_the_grid(training):
    rows = run_classic.test_one_person(1, *training, load=fake_load)
    assert list(rows.columns) == ["model", "channels", "trials", "person", "accuracy"]
    assert len(rows) == 2 * 3 * 6
    assert rows.accuracy.min() > 0.9


def test_no_leak_from_the_test_person(training):
    """The test person's own training data and test labels must not help the model.

    With labels swapped everywhere for the test person only, a model that never saw them
    at N = 0 must be wrong almost always.
    """
    def swapped(person):
        X, y, meta = fake_load(person)
        return X, np.where(y == "left_hand", "right_hand", "left_hand"), meta

    covs, labels = training
    labels = {**labels, 1: swapped(1)[1]}
    rows = run_classic.test_one_person(1, covs, labels, load=swapped)
    assert rows[rows.trials == 0].accuracy.max() < 0.1


def test_chance_level_without_signal():
    load = lambda person: fake_load(person, signal=1.0)
    covs, labels = run_classic.prepare_training([1, 2, 3], load=load)
    rows = run_classic.test_one_person(2, covs, labels, load=load)
    assert 0.4 < rows.accuracy.mean() < 0.6
