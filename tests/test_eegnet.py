"""Tests for EEGNet, with made-up people and little training (fast)."""
import numpy as np
import pytest
import torch

import eegnet
import run_eegnet
from test_classic import fake_load

QUICK = dict(channel_sets=(9,), trial_counts=(0, 20), pretrain_settings={"epochs": 15})


def test_size_and_output():
    model = eegnet.make_eegnet(27)
    assert sum(p.numel() for p in model.parameters()) == 2050
    assert set(eegnet.predict(model, np.zeros((3, 27, 641)))) <= set(eegnet.CLASSES)


def test_learns_an_easy_signal():
    rows = run_eegnet.test_one_person(1, [1, 2, 3], load=fake_load, **QUICK)
    assert list(rows.trials) == [0, 20]
    assert rows.accuracy.min() > 0.9


def test_no_leak_from_the_test_person():
    """With the test person's labels swapped, a model that never saw them must be wrong."""
    def load(person):
        X, y, meta = fake_load(person)
        return X, (np.where(y == "left_hand", "right_hand", "left_hand") if person == 1 else y), meta

    rows = run_eegnet.test_one_person(1, [1, 2, 3], load=load, **{**QUICK, "trial_counts": (0,)})
    assert rows.accuracy.max() < 0.1


def test_only_calibration_trials_reach_the_training(monkeypatch):
    """Give the test trials huge values, then check that no training step ever sees them."""
    def load(person):
        X, y, meta = fake_load(person)
        if person == 1:
            X[160:] += 1e6
        return X, y, meta

    seen = []
    real_train = eegnet.train

    def spy(model, X, y, **settings):
        seen.append(len(X))
        assert np.abs(X).max() < 1000
        return real_train(model, X, y, **{**settings, "epochs": 1})

    monkeypatch.setattr(eegnet, "train", spy)
    run_eegnet.test_one_person(1, [1, 2, 3], load=load, channel_sets=(9,))
    # Two pretrainings on the 2 other people (480 trials), and one fine-tuning for each N
    assert seen == [480, 480, 10, 20, 40, 80, 160]


def test_fine_tuning_leaves_the_pretrained_model_unchanged():
    X, y, _ = fake_load(1)
    model = eegnet.make_eegnet(27)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    tuned = eegnet.fine_tune(model, X[:20], y[:20], epochs=2)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    # The weights change, but the stored averages of the normalisation layers do not
    after = tuned.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)
    assert all(torch.equal(before[k], after[k]) for k in before if "running" in k)


@pytest.mark.parametrize("seed", [0, 1])
def test_same_seed_gives_the_same_model(seed):
    X, y, _ = fake_load(1)
    a, b = (eegnet.pretrain(X[:32], y[:32], seed=seed, epochs=1).state_dict() for _ in range(2))
    assert all(torch.equal(a[k], b[k]) for k in a)
