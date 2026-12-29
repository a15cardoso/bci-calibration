"""Step 5: choose the EEGNet settings, then compare fine-tuning all layers or only one.

From the bci-calibration folder, in this order:

    python src/eegnet_layers.py tune             # 1. choose the settings (needs a GPU)
    python src/eegnet_layers.py run --people 5   # 2. quick check with subjects 1-5
    python src/eegnet_layers.py run              # 3. everyone (needs a GPU)

Three ways to fine-tune, all starting from the same pretrained network:

    eegnet         all layers (the same as run_eegnet.py)
    eegnet_last    only the last layer, which chooses left or right
    eegnet_first   only the first layer, the time filters

"tune" uses only subjects 13, 40 and 59. They are never test people, so nothing leaks.
Everything is saved as it goes: after a stop, the same command continues from there.
"""

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch

import eegnet
from alignment import align_test_person
from cache import load_cached
from config import (CHANNEL_SETS, NOT_FOR_TEST, RESULTS, SUBJECTS, TEST_SUBJECTS, TRIAL_COUNTS,
                    WINDOW_NAME)
from data import first_trials, pick_channels, split_trials
from run_classic import COLUMNS, save
from run_eegnet import training_data

# name in the results file: the layer that is trained (None = all layers)
LAYERS = {"eegnet": None, "eegnet_last": "final_layer", "eegnet_first": "conv_temporal"}

# --- Settings to try. The first of each list is the one used so far ---
PRETRAIN_OPTIONS = [
    eegnet.PRETRAIN,                                                  # 30 epochs, 0.001
    {**eegnet.PRETRAIN, "epochs": 60},
    {**eegnet.PRETRAIN, "learning_rate": 3e-3},
]
FINE_TUNE_OPTIONS = [
    eegnet.FINE_TUNE,                                                 # 30 epochs, 0.0005
    {**eegnet.FINE_TUNE, "epochs": 20, "learning_rate": 1e-4},
    {**eegnet.FINE_TUNE, "learning_rate": 2e-3},
    {**eegnet.FINE_TUNE, "epochs": 100},
]
TUNE_CHANNELS = 27
TUNE_TRIALS = [10, 20, 40, 80]     # subject 59 has only 80 trials before the last 80
TUNE_SEEDS = [0, 1]                # two random starts, because one alone is noisy
MARGIN = 0.02                      # only leave the settings used so far for 2 points or more

CHOSEN = RESULTS / f"eegnet_settings_{WINDOW_NAME}.json"
CURRENT = {"pretrain": eegnet.PRETRAIN, "fine_tune": {name: eegnet.FINE_TUNE for name in LAYERS}}


def fine_tune(model, X_cal, y_cal, layer, seed, settings):
    """Like eegnet.fine_tune, but can train only one layer. Works on a copy of the model."""
    model = copy.deepcopy(model)
    if layer is not None:
        for name, weights in model.named_parameters():
            weights.requires_grad = name.startswith(layer + ".")      # False = stays as it was
    return eegnet.train(model, X_cal, y_cal, seed=seed, freeze_norm=True, **settings)


def accuracy_of(model, X, y):
    return np.mean(eegnet.predict(model, X) == y)


# --- 1. Choose the settings ---

def tune_one_person(person, subjects, done=(), load=load_cached, channels=TUNE_CHANNELS,
                    pretrain_options=None, fine_tune_options=None, seeds=TUNE_SEEDS):
    """Try all the settings on one person. Gives one table for each pretrained network.

    The last 80 trials are for testing and the ones before are for calibration.
    `done` has the (pretrain option, seed) pairs to leave out.
    """
    if person in TEST_SUBJECTS:
        raise ValueError(f"Subject {person} is a test person, so they cannot choose settings")
    pretrain_options = PRETRAIN_OPTIONS if pretrain_options is None else pretrain_options
    fine_tune_options = FINE_TUNE_OPTIONS if fine_tune_options is None else fine_tune_options
    todo = [(p, s) for p in range(len(pretrain_options)) for s in seeds if (p, s) not in done]
    if not todo:
        return

    X, y, _ = load(person)
    X = pick_channels(X, channels)
    X_pool, y_pool, X_test, y_test = X[:-80], y[:-80], X[-80:], y[-80:]
    others = [p for p in subjects if p != person]
    X_train, y_train = training_data(others, channels, True, load)
    scale = X_train.std()
    X_train /= scale

    for p, seed in todo:
        model = eegnet.pretrain(X_train, y_train, seed=seed, **pretrain_options[p])
        rows = []
        for n_trials in TUNE_TRIALS:
            X_cal, y_cal = first_trials(X_pool, y_pool, n_trials)
            X_cal, X_out = align_test_person(X_cal, X_test)
            for name, layer in LAYERS.items():
                for f, settings in enumerate(fine_tune_options):
                    tuned = fine_tune(model, X_cal / scale, y_cal, layer, seed, settings)
                    rows.append([person, seed, p, name, f, n_trials,
                                 accuracy_of(tuned, X_out / scale, y_test)])
        yield pd.DataFrame(rows, columns=["person", "seed", "pretrain", "model", "fine_tune",
                                          "trials", "accuracy"])


def best_option(means, margin=MARGIN):
    """The best option, but option 0 (used so far) wins if the gain is smaller than the margin."""
    best = means.idxmax()
    return int(best) if means[best] >= means[0] + margin - 1e-9 else 0


def choose(results):
    """Choose one pretraining for everything, then one fine-tuning for each kind of layers."""
    p = best_option(results.groupby("pretrain").accuracy.mean())
    kept = results[results.pretrain == p]
    return {"pretrain": PRETRAIN_OPTIONS[p],
            "fine_tune": {name: FINE_TUNE_OPTIONS[
                best_option(kept[kept.model == name].groupby("fine_tune").accuracy.mean())]
                for name in LAYERS}}


def tune():
    path = RESULTS / f"tune_eegnet_{WINDOW_NAME}.csv"
    options = {"pretrain": PRETRAIN_OPTIONS, "fine_tune": FINE_TUNE_OPTIONS,
               "channels": TUNE_CHANNELS, "trials": TUNE_TRIALS, "device": eegnet.DEVICE}
    keep_settings(path, options)
    results = pd.read_csv(path) if path.exists() else None
    total = len(NOT_FOR_TEST) * len(PRETRAIN_OPTIONS) * len(TUNE_SEEDS)
    print(f"Choosing settings with subjects {NOT_FOR_TEST}, on {eegnet.DEVICE}. Results: {path}")

    start = time.time()
    for person in NOT_FOR_TEST:
        done = set() if results is None else {
            (int(p), int(s)) for p, s in
            results[results.person == person][["pretrain", "seed"]].drop_duplicates().to_numpy()}
        for new in tune_one_person(person, SUBJECTS, done):
            results = new if results is None else pd.concat([results, new], ignore_index=True)
            save(results, path)
            count = len(results[["person", "seed", "pretrain"]].drop_duplicates())
            print(f"[{count}/{total}] subject {person}, "
                  f"{(time.time() - start) / 60:.0f} min since the start", flush=True)

    print("\nPretraining options, mean accuracy (%):")
    for p, mean in results.groupby("pretrain").accuracy.mean().items():
        print(f"  {p}: {100 * mean:.1f}   {PRETRAIN_OPTIONS[p]}")
    chosen = choose(results)
    kept = results[results.pretrain == PRETRAIN_OPTIONS.index(chosen["pretrain"])]
    print("\nFine-tuning options with the chosen pretraining, mean accuracy (%):")
    print((100 * kept.pivot_table(index="fine_tune", columns="model", values="accuracy")).round(1))
    for f, settings in enumerate(FINE_TUNE_OPTIONS):
        print(f"  {f}: {settings}")
    CHOSEN.write_text(json.dumps(chosen, indent=2))
    print(f"\nChosen settings, saved in {CHOSEN}:\n{json.dumps(chosen, indent=2)}")


# --- 2. The experiment ---

def test_one_person(person, subjects, settings, load=load_cached,
                    channel_sets=tuple(CHANNEL_SETS), trial_counts=tuple(TRIAL_COUNTS)):
    """Fill the grid for one test person. Returns the results and the pretrained weights."""
    others = [p for p in subjects if p != person]    # the test person is never in here
    X, y, meta = load(person)

    rows, weights = [], {}
    for n_channels in channel_sets:
        X_pool, y_pool, X_test, y_test = split_trials(pick_channels(X, n_channels), y, meta)
        for aligned in (False, True):                # N = 0: nobody is aligned
            counts = [n for n in trial_counts if (n > 0) == aligned]
            if not counts:
                continue
            X_train, y_train = training_data(others, n_channels, aligned, load)
            scale = X_train.std()                    # one number, from training people only
            X_train /= scale
            model = eegnet.pretrain(X_train, y_train, seed=person, **settings["pretrain"])
            del X_train                              # free the memory
            weights[f"{n_channels}channels_{'aligned' if aligned else 'not_aligned'}"] = {
                "scale": float(scale),
                "weights": {k: v.cpu().clone() for k, v in model.state_dict().items()}}

            for n_trials in counts:
                X_cal, y_cal = first_trials(X_pool, y_pool, n_trials)
                X_cal, X_out = align_test_person(X_cal, X_test)
                for name, layer in LAYERS.items():
                    tuned = model                    # N = 0: no fine-tuning, same for all three
                    if n_trials > 0:
                        tuned = fine_tune(model, X_cal / scale, y_cal, layer, person,
                                          settings["fine_tune"][name])
                    rows.append([name, n_channels, n_trials, person,
                                 accuracy_of(tuned, X_out / scale, y_test)])
    return pd.DataFrame(rows, columns=COLUMNS), weights


test_one_person.__test__ = False    # the name starts with "test", but it is not a pytest test


def keep_settings(path, settings):
    """Write the settings next to the results, and never mix two settings in one file."""
    note = path.with_name(path.stem + "_settings.json")
    if path.exists() and (not note.exists() or json.loads(note.read_text()) != settings):
        raise SystemExit(f"{path.name} was made with other settings, or on another kind of "
                         f"processor. Move it (and {note.name}) somewhere else first.")
    note.parent.mkdir(exist_ok=True)
    note.write_text(json.dumps(settings, indent=2))


def run(n_people):
    subjects = SUBJECTS[:n_people]
    full = len(subjects) == len(SUBJECTS)
    stem = (f"eegnet_layers_{WINDOW_NAME}" if full
            else f"check_eegnet_layers_{len(subjects)}people_{WINDOW_NAME}")
    path = RESULTS / f"{stem}.csv"

    if CHOSEN.exists():
        settings = json.loads(CHOSEN.read_text())
    elif full:
        raise SystemExit("Choose the settings first: python src/eegnet_layers.py tune")
    else:
        settings = CURRENT
        print("No chosen settings yet: this check uses the ones in eegnet.py")
    keep_settings(path, {**settings, "device": eegnet.DEVICE})

    results = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    done = set(results["person"])
    todo = [p for p in subjects if p in TEST_SUBJECTS and p not in done]
    print(f"{len(done)} people done, {len(todo)} to do, on {eegnet.DEVICE}. Results: {path}")

    folder = RESULTS / f"{stem}_weights"
    folder.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for i, person in enumerate(todo, 1):
        new, weights = test_one_person(person, subjects, settings)
        torch.save(weights, folder / f"sub-{person:02d}.pt")
        results = new if results.empty else pd.concat([results, new], ignore_index=True)
        save(results, path)
        print(f"[{i}/{len(todo)}] person {person} finished, "
              f"{(time.time() - start) / 60:.0f} min since the start", flush=True)

    if len(results):
        print("\nMean accuracy (%):")
        print((100 * results.pivot_table(index=["model", "channels"], columns="trials",
                                         values="accuracy")).round(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["tune", "run"],
                        help="tune: choose the settings. run: do the experiment")
    parser.add_argument("--people", type=int, default=len(SUBJECTS),
                        help="only for run: use the first people, for a quick check")
    args = parser.parse_args()
    if args.what == "tune":
        tune()
    else:
        run(args.people)


if __name__ == "__main__":
    main()
