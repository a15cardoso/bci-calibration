"""Load the Dreyer2023 motor imagery data, one person at a time."""

from typing import Any

import pandas as pd
from moabb.datasets import Dreyer2023
from moabb.paradigms import LeftRightImagery

# Runs to leave out, as {subject: [run names]}.
# Subject 13's R6 file is a copy of subject 14's R3 recording, with other labels.
BAD_RUNS = {13: ["5R6online"]}

# People who should not be used as the test person.
# Subject 59 (A59 in the paper) has no runs R5 and R6, so only 160 trials.
NOT_FOR_TEST = [59]

# Everyone who can be the test person
TEST_SUBJECTS = [s for s in range(1, 88) if s not in NOT_FOR_TEST]


# X is typed as Any because it is an array or an Epochs object (see return_epochs).
def load_subject(
    subject_id, channels=None, fmin=8, fmax=30, return_epochs=False
) -> tuple[Any, Any, pd.DataFrame]:
    """Load all left/right hand trials of one person.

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

    Returns
    -------
    X : array (trials, channels, time samples), in microvolts
        Trials are in recording order. Channels follow the order you asked for.
    y : array of "left_hand" / "right_hand"
    meta : DataFrame with one row per trial: subject, session, run
    """
    paradigm = LeftRightImagery(fmin=fmin, fmax=fmax, channels=channels)
    X, y, meta = paradigm.get_data(
        dataset=Dreyer2023(), subjects=[subject_id], return_epochs=return_epochs
    )
    keep = ~meta["run"].isin(BAD_RUNS.get(subject_id, [])).to_numpy()
    return X[keep], y[keep], meta[keep].reset_index(drop=True)
