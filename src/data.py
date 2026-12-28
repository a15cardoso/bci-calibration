"""Load the Dreyer2023 data, split the trials and choose channels.

Typical use, for one test person:

    X, y, meta = load_for_models(1)
    X = pick_channels(X, 9)
    X_pool, y_pool, X_test, y_test = split_trials(X, y, meta)
    X_cal, y_cal = first_trials(X_pool, y_pool, 20)
"""

from typing import Any

import numpy as np
import pandas as pd
from moabb.datasets import Dreyer2023
from moabb.paradigms import LeftRightImagery

from config import (BAD_RUNS, CALIBRATION_RUNS, CH27, CHANNEL_SETS, FMAX, FMIN,
                    N_CALIBRATION_POOL, N_TEST, RESAMPLE, TEST_RUNS, TRIAL_COUNTS,
                    WINDOW)
from config import TEST_SUBJECTS  # noqa: F401  (so "from data import TEST_SUBJECTS" works)


# X is typed as Any because it is an array or an Epochs object (see return_epochs).
def load_subject(
    subject_id, channels=None, fmin=FMIN, fmax=FMAX, return_epochs=False, resample=None
) -> tuple[Any, Any, pd.DataFrame]:
    """Load all left/right hand trials of one person. Flexible, for exploring.

    For the models, use load_for_models instead.

    Parameters
    ----------
    subject_id : int
        From 1 to 87.
    channels : list of str, optional
        For example ["C3", "C4"]. None loads all 27 EEG channels.
    fmin, fmax : float
        Band-pass filter limits in Hz.
    return_epochs : bool
        If True, X is an MNE Epochs object (in volts) instead of an array.
    resample : float, optional
        New number of samples per second. None keeps the original 512.

    Returns
    -------
    X : array (trials, channels, time samples), in microvolts
        Trials are in recording order. Channels follow the order you asked for.
    y : array of "left_hand" / "right_hand"
    meta : DataFrame with one row per trial: subject, session, run
    """
    paradigm = LeftRightImagery(fmin=fmin, fmax=fmax, channels=channels, resample=resample)
    X, y, meta = paradigm.get_data(
        dataset=Dreyer2023(), subjects=[subject_id], return_epochs=return_epochs
    )
    keep = ~meta["run"].isin(BAD_RUNS.get(subject_id, [])).to_numpy()
    return X[keep], y[keep], meta[keep].reset_index(drop=True)


def load_for_models(subject_id) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load one person with the project settings: 8-30 Hz, 128 Hz sampling, float32.

    The 27 channels are always in the order of CH27 in config.py.
    """
    X, y, meta = load_subject(subject_id, channels=CH27, resample=RESAMPLE)
    return X.astype(np.float32), y, meta


def crop_window(X):
    """Keep only the part of each trial set by WINDOW in config.py (seconds 1 to 5).

    X must be a whole trial, starting when the arrow appears (from load_for_models).
    """
    start, end = (int(seconds * RESAMPLE) for seconds in WINDOW)
    if X.shape[-1] < end:
        raise ValueError(f"Expected at least {end} time samples, got {X.shape[-1]}")
    return X[..., start:end]


def pick_channels(X, n_channels):
    """Keep only the 9, 16 or 27 channels of one channel set.

    X must come from load_for_models (27 channels in CH27 order).
    """
    if X.shape[1] != len(CH27):
        raise ValueError(f"Expected {len(CH27)} channels, got {X.shape[1]}")
    positions = [CH27.index(name) for name in CHANNEL_SETS[n_channels]]
    return X[:, positions]


def split_trials(X, y, meta):
    """Split the TEST PERSON's trials: runs 1-4 for calibration, runs 5-6 for testing.

    Returns X_pool, y_pool (160 trials) and X_test, y_test (80 trials).
    The test trials must never be used for training, alignment or choosing settings.
    """
    run = meta["run"]
    pool = run.isin(CALIBRATION_RUNS).to_numpy()
    test = run.isin(TEST_RUNS).to_numpy()
    if pool.sum() != N_CALIBRATION_POOL or test.sum() != N_TEST:
        raise ValueError(
            f"Subject {meta['subject'].iloc[0]} has {pool.sum()} calibration and "
            f"{test.sum()} test trials, so they cannot be a test person"
        )
    # Every calibration trial must have been recorded before every test trial
    if np.flatnonzero(pool).max() > np.flatnonzero(test).min():
        raise ValueError("Trials are not in recording order")
    return X[pool], y[pool], X[test], y[test]


def first_trials(X_pool, y_pool, n_trials):
    """Take the first n_trials of the calibration pool (0 gives empty arrays)."""
    if n_trials not in TRIAL_COUNTS:
        raise ValueError(f"n_trials must be one of {TRIAL_COUNTS}")
    return X_pool[:n_trials], y_pool[:n_trials]
