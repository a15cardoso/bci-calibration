"""Run the full experiment for the two classic models and save the accuracies.

From the bci-calibration folder:

    python src/run_classic.py --people 5     # quick check with subjects 1-5
    python src/run_classic.py                # everyone (long: run overnight)

Each test person is saved as soon as they are finished. If the run stops,
start it again with the same command and it continues where it was.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

from alignment import align_test_person, align_training_person
from cache import load_cached
from config import CHANNEL_SETS, RESULTS, SUBJECTS, TEST_SUBJECTS, TRIAL_COUNTS, WINDOW_NAME
from data import first_trials, pick_channels, split_trials
from models import CLASSIC_MODELS

COLUMNS = ["model", "channels", "trials", "person", "accuracy"]


def prepare_training(subjects, load=load_cached):
    """Compute every person's covariances once, as {(model, channels, aligned): {person: cov}}.

    Here each person is prepared as a TRAINING person (aligned with all their trials).
    Also returns the labels, as {person: y}.
    """
    covs = {(m, c, a): {} for m in CLASSIC_MODELS for c in CHANNEL_SETS for a in (True, False)}
    labels = {}
    for person in subjects:
        X, labels[person], _ = load(person)
        for n_channels in CHANNEL_SETS:
            picked = pick_channels(X, n_channels)
            for aligned in (True, False):
                signals = align_training_person(picked) if aligned else picked
                for name, (covariance, _) in CLASSIC_MODELS.items():
                    # float32 halves the memory needed
                    covs[name, n_channels, aligned][person] = covariance(signals).astype(np.float32)
    return covs, labels


def test_one_person(person, covs, labels, load=load_cached):
    """Fill the whole grid for one test person. Returns one result per row."""
    X, y, meta = load(person)
    others = [p for p in labels if p != person]      # the test person is never in here
    y_others = np.concatenate([labels[p] for p in others])

    rows = []
    for n_channels in CHANNEL_SETS:
        X_pool, y_pool, X_test, y_test = split_trials(pick_channels(X, n_channels), y, meta)
        for name, (covariance, make_model) in CLASSIC_MODELS.items():
            for n_trials in TRIAL_COUNTS:
                aligned = n_trials > 0               # N = 0: nobody is aligned
                train = np.concatenate([covs[name, n_channels, aligned][p] for p in others])
                X_cal, y_cal = first_trials(X_pool, y_pool, n_trials)
                X_cal, X_out = align_test_person(X_cal, X_test)

                y_train = y_others
                if n_trials > 0:                     # add the calibration trials and refit
                    train = np.concatenate([train, covariance(X_cal)])
                    y_train = np.concatenate([y_others, y_cal])

                model = make_model().fit(train.astype(np.float64), y_train)
                accuracy = np.mean(model.predict(covariance(X_out)) == y_test)
                rows.append([name, n_channels, n_trials, person, accuracy])
    return pd.DataFrame(rows, columns=COLUMNS)


test_one_person.__test__ = False    # the name starts with "test", but it is not a pytest test


def save(results, path):
    """Write the CSV safely. Waits if the file is locked (open in Excel, or OneDrive)."""
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    results.to_csv(temporary, index=False)
    for _ in range(60):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            print(f"{path.name} is locked. Close it if it is open in Excel. Trying again...")
            time.sleep(5)
    raise PermissionError(f"Could not write {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--people", type=int, default=len(SUBJECTS),
                        help="use only the first people, for a quick check")
    parser.add_argument("--skip", type=int, nargs="*", default=[],
                        help="people not to test for now (they are still training people)")
    args = parser.parse_args()
    subjects = SUBJECTS[:args.people]

    # Quick checks get their own file, because they train on fewer people
    full = len(subjects) == len(SUBJECTS)
    path = RESULTS / (f"classic_{WINDOW_NAME}.csv" if full
                      else f"check_classic_{len(subjects)}people_{WINDOW_NAME}.csv")
    results = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    done = set(results["person"])
    todo = [p for p in subjects if p in TEST_SUBJECTS and p not in done and p not in args.skip]
    print(f"{len(done)} people done, {len(todo)} to do. Results: {path}")
    if args.skip:
        print(f"Skipped as test people for now: {args.skip}")
    if not todo:
        return

    start = time.time()
    covs, labels = prepare_training(subjects)
    print(f"Data ready in {time.time() - start:.0f} s")

    for i, person in enumerate(todo, 1):
        start = time.time()
        new = test_one_person(person, covs, labels)
        results = new if results.empty else pd.concat([results, new], ignore_index=True)
        save(results, path)
        print(f"[{i}/{len(todo)}] person {person} finished in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
