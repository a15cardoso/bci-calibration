# BCI calibration

Final project for a Master's machine learning course.

A brain-computer interface (BCI) can detect from brain signals (EEG) whether a person is imagining moving their left or right hand. It usually has to be calibrated for each new person, which takes time, and it works much better for some people than for others. This project studies that calibration step with a public dataset of 87 people.

One of the objectives (2b) is to predict who will be a low performer, using resting EEG and questionnaires collected before the task.

**Status:** the data has been loaded and explored. No models have been trained yet.

## Data

We use [Dreyer2023](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Dreyer2023.html), loaded with the MOABB library.

| | |
|---|---|
| People | 87 |
| Task | Imagine moving the left or right hand |
| Signal | 27 EEG channels, 512 Hz |
| Trials | 240 per person: 6 runs of 40, half left and half right |
| Runs R1-R2 | Calibration, without real feedback |
| Runs R3-R6 | Online, with real feedback |
| Also available | Eyes-open and eyes-closed resting EEG, questionnaires, online accuracy |

Two people have incomplete data:

- **Subject 59** (A59 in the paper) has no runs R5 and R6, so they are not used as a test person.
- **Subject 13** has a wrong R6 file: it is a copy of subject 14's R3 recording. `load_subject` leaves that run out.

The data is not stored in this repository. It is downloaded to `mne_data` in your home folder the first time you load a person (about 150 MB each).

## Folders

| Folder | Contents |
|---|---|
| `notebooks/` | Exploration, numbered in order |
| `src/` | Reusable code |
| `results/` | CSV files with accuracies (empty for now) |
| `figures/` | Plots for the slides |

## How to run

The project was developed with Python 3.10. From this folder, in Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install moabb==1.5.0 mne==1.12.1 numpy==2.2.6 pandas==2.3.3 matplotlib==3.10.9 ipykernel
```

Then open `notebooks/01_look_at_data.ipynb` in VS Code, choose the `.venv` kernel and run all cells.

To load one person in a new notebook:

```python
import sys
sys.path.append("../src")

from data import load_subject, TEST_SUBJECTS

X, y, meta = load_subject(1)                            # all 27 channels, 8-30 Hz
X, y, meta = load_subject(1, channels=["C3", "C4"])     # only two channels
```

- `X`: the signals, as (trials, channels, time samples), in the order they were recorded
- `y`: `left_hand` or `right_hand` for each trial
- `meta`: the person, session and run of each trial
- `TEST_SUBJECTS`: the people who can be used as the test person

## Reference

Dreyer, P., Roc, A., Pillette, L., Rimbert, S., & Lotte, F. (2023). A large EEG database with users' profile information for motor imagery brain-computer interface research. *Scientific Data*. https://doi.org/10.1038/s41597-023-02445-z

The dataset is shared under the CC BY 4.0 license.
