"""Tests for choosing the settings and fine-tuning one layer, with made-up people (fast)."""
import numpy as np
import pandas as pd
import pytest
import torch

import eegnet
import eegnet_layers
import run_eegnet
from test_classic import fake_load

FAST = {"pretrain": {**eegnet.PRETRAIN, "epochs": 1},
        "fine_tune": {name: {**eegnet.FINE_TUNE, "epochs": 2} for name in eegnet_layers.LAYERS}}


@pytest.mark.parametrize("layer", eegnet_layers.LAYERS.values())
def test_only_the_chosen_layer_changes(layer):
    X, y, _ = fake_load(1)
    model = eegnet.make_eegnet(9).to(eegnet.DEVICE)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    tuned = eegnet_layers.fine_tune(model, X[:20, :9], y[:20], layer, 0, FAST["fine_tune"]["eegnet"])
    after = tuned.state_dict()
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    if layer is None:
        assert {k.split(".")[0] for k in changed} >= {"conv_temporal", "conv_spatial", "final_layer"}
        assert not any("running" in k for k in changed)
    else:
        assert changed and all(k.startswith(layer + ".") for k in changed)


def test_all_layers_gives_the_same_as_run_eegnet():
    few = dict(load=fake_load, channel_sets=(9,), trial_counts=(0, 20))
    old = run_eegnet.test_one_person(1, [1, 2, 3], pretrain_settings={"epochs": 1}, **few)
    settings = {**FAST, "fine_tune": eegnet_layers.CURRENT["fine_tune"]}
    new, weights = eegnet_layers.test_one_person(1, [1, 2, 3], settings, **few)
    same = new[new.model == "eegnet"].reset_index(drop=True)
    pd.testing.assert_frame_equal(same, old)
    assert len(new) == 3 * 2 and new[new.trials == 0].accuracy.nunique() == 1
    assert set(weights) == {"9channels_aligned", "9channels_not_aligned"}
    model = eegnet.make_eegnet(9)
    model.load_state_dict(weights["9channels_aligned"]["weights"])      # they can be used again


def test_test_people_cannot_choose_settings():
    with pytest.raises(ValueError, match="test person"):
        next(eegnet_layers.tune_one_person(1, [1, 2, 3], load=fake_load))


def test_tuning_never_trains_on_the_last_80_trials(monkeypatch):
    """Subject 59 has 160 trials. Give the last 80 huge values: training must not see them."""
    def load(person):
        X, y, meta = fake_load(person)
        if person == 59:
            X, y, meta = X[:160].copy(), y[:160], meta[:160]
            X[80:] += 1e6
        return X, y, meta

    seen = []

    def spy(model, X, y, **settings):
        seen.append(len(X))
        assert np.abs(X).max() < 1000
        return model

    monkeypatch.setattr(eegnet, "train", spy)
    tables = list(eegnet_layers.tune_one_person(
        59, [1, 2, 59], done={(0, 0)}, load=load, channels=9,
        pretrain_options=[eegnet.PRETRAIN], fine_tune_options=[eegnet.FINE_TUNE]))
    assert len(tables) == 1 and set(tables[0].seed) == {1}      # seed 0 was already done
    assert seen == [480] + [10] * 3 + [20] * 3 + [40] * 3 + [80] * 3


def test_small_gains_keep_the_settings_used_so_far():
    assert eegnet_layers.best_option(pd.Series([0.60, 0.61, 0.59])) == 0
    assert eegnet_layers.best_option(pd.Series([0.60, 0.61, 0.63])) == 2


def test_two_settings_are_never_mixed(tmp_path):
    path = tmp_path / "results.csv"
    eegnet_layers.keep_settings(path, {"epochs": 30})
    path.write_text("results")
    eegnet_layers.keep_settings(path, {"epochs": 30})           # the same: continues
    with pytest.raises(SystemExit, match="other settings"):
        eegnet_layers.keep_settings(path, {"epochs": 60})
