"""All project settings in one place. Change them here, not in the other files."""

from pathlib import Path

# --- Signal ---
FMIN, FMAX = 8, 30     # band-pass filter, in Hz
RESAMPLE = 128         # samples per second used for the models (the original is 512)

# Part of each trial used by the models, in seconds after the arrow appears.
# The first second is left out: it has the brain's reaction to SEEING the arrow, and
# EEGNet used that instead of the imagined movement (see docs/05_eegnet.md).
WINDOW = (1, 5)
WINDOW_NAME = f"{WINDOW[0]}-{WINDOW[1]}s"      # goes into the names of the result files

# --- People ---
SUBJECTS = list(range(1, 88))

# Runs to leave out, as {subject: [run names]}.
# Subject 13's R6 file is a copy of subject 14's R3 recording, with other labels.
BAD_RUNS = {13: ["5R6online"]}

# People who cannot be the test person, because they do not have all 160 + 80 trials.
# 13 has no valid run 6 (see BAD_RUNS); 40 has only 32 trials in run 3 (the recording
# was cut short); 59 (A59 in the paper) has no runs 5 and 6.
# They can still be used as training people.
NOT_FOR_TEST = [13, 40, 59]
TEST_SUBJECTS = [s for s in SUBJECTS if s not in NOT_FOR_TEST]

# --- Split of the test person's trials ---
CALIBRATION_RUNS = ["0R1acquisition", "1R2acquisition", "2R3online", "3R4online"]
TEST_RUNS = ["4R5online", "5R6online"]
N_CALIBRATION_POOL = 160
N_TEST = 80
TRIAL_COUNTS = [0, 10, 20, 40, 80, 160]   # calibration trials to compare

# --- Channel sets (each one contains the smaller ones) ---
CH9 = ["FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4"]
CH16 = CH9 + ["FC1", "FC2", "C1", "C2", "CP1", "CP2", "Pz"]
CH27 = CH16 + ["Fz", "F3", "F4", "FC5", "FC6", "C5", "C6", "CP5", "CP6", "P3", "P4"]
CHANNEL_SETS = {9: CH9, 16: CH16, 27: CH27}

# --- Folders ---
PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
# The folder name has the signal settings, so changing them never mixes old and new data
CACHE = PROJECT / "cache" / f"{FMIN}-{FMAX}Hz_{RESAMPLE}Hz"
