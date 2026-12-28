"""Run the experiment for EEGNet and save the accuracies.

From the bci-calibration folder:

    python src/run_eegnet.py --people 5 --workers 4   # quick check with subjects 1-5
    python src/run_eegnet.py                          # everyone (needs a GPU)

Same people, trials, channels and test trials as run_classic.py, so the results can be
compared. Each test person is saved when finished, and a restart continues from there.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch

import eegnet
from alignment import align_test_person, align_training_person
from cache import load_cached
from config import CHANNEL_SETS, RESULTS, SUBJECTS, TEST_SUBJECTS, TRIAL_COUNTS, WINDOW_NAME
from data import first_trials, pick_channels, split_trials
from run_classic import COLUMNS, save


def training_data(others, n_channels, aligned, load=load_cached):
    """Put the signals and labels of all training people together."""
    signals, labels = [], []
    for person in others:
        X, y, _ = load(person)
        X = pick_channels(X, n_channels)[..., :eegnet.N_TIMES]
        signals.append(align_training_person(X) if aligned else X)
        labels.append(y)
    return np.concatenate(signals), np.concatenate(labels)


def test_one_person(person, subjects, load=load_cached, channel_sets=tuple(CHANNEL_SETS),
                    trial_counts=tuple(TRIAL_COUNTS), pretrain_settings=None):
    """Fill the grid for one test person. Returns one result per row."""
    others = [p for p in subjects if p != person]    # the test person is never in here
    X, y, meta = load(person)

    rows = []
    for n_channels in channel_sets:
        X_pool, y_pool, X_test, y_test = split_trials(pick_channels(X, n_channels), y, meta)
        for aligned in (False, True):                # N = 0: nobody is aligned
            counts = [n for n in trial_counts if (n > 0) == aligned]
            if not counts:
                continue
            X_train, y_train = training_data(others, n_channels, aligned, load)
            scale = X_train.std()                    # one number, from training people only
            X_train /= scale
            model = eegnet.pretrain(X_train, y_train, seed=person, **(pretrain_settings or {}))
            del X_train                              # free the memory

            for n_trials in counts:
                X_cal, y_cal = first_trials(X_pool, y_pool, n_trials)
                X_cal, X_out = align_test_person(X_cal, X_test)
                tuned = model
                if n_trials > 0:                     # always start from the pretrained model
                    tuned = eegnet.fine_tune(model, X_cal / scale, y_cal, seed=person)
                accuracy = np.mean(eegnet.predict(tuned, X_out / scale) == y_test)
                rows.append(["eegnet", n_channels, n_trials, person, accuracy])
    return pd.DataFrame(rows, columns=COLUMNS)


test_one_person.__test__ = False    # the name starts with "test", but it is not a pytest test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--people", type=int, default=len(SUBJECTS),
                        help="use only the first people, for a quick check")
    parser.add_argument("--workers", type=int, default=1,
                        help="people tested at the same time (each one needs memory)")
    args = parser.parse_args()
    subjects = SUBJECTS[:args.people]

    # Quick checks get their own file, because they train on fewer people
    full = len(subjects) == len(SUBJECTS)
    path = RESULTS / (f"eegnet_{WINDOW_NAME}.csv" if full
                      else f"check_eegnet_{len(subjects)}people_{WINDOW_NAME}.csv")
    results = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    done = set(results["person"])
    todo = [p for p in subjects if p in TEST_SUBJECTS and p not in done]
    print(f"{len(done)} people done, {len(todo)} to do, on {eegnet.DEVICE}. Results: {path}")

    start = time.time()
    # With several workers, each one uses a single processor core
    setup = dict(initializer=torch.set_num_threads, initargs=(1,)) if args.workers > 1 else {}
    with ProcessPoolExecutor(args.workers, **setup) as pool:
        jobs = {pool.submit(test_one_person, p, subjects): p for p in todo}
        for i, job in enumerate(as_completed(jobs), 1):
            new = job.result()
            results = new if results.empty else pd.concat([results, new], ignore_index=True)
            save(results, path)
            print(f"[{i}/{len(todo)}] person {jobs[job]} finished, "
                  f"{(time.time() - start) / 60:.0f} min since the start", flush=True)


if __name__ == "__main__":
    main()
