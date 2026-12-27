# How little calibration is enough, and for whom?

Group project for the course *Machine Learning and Neural Networks for Neuroscience* (2026-2027).

A brain-computer interface (BCI) can detect from brain signals (EEG) whether a person is imagining moving their left or right hand. Each new user normally has to calibrate it first, by recording many labelled trials with many electrodes. We want to know how much of that can be skipped, and for which people it does not work.

## Research questions

1. **Main:** what is the smallest calibration (number of labelled trials and number of EEG channels) a new user needs before accuracy drops, for three types of model?
2. **Second:** who are the low performers, why do they fail, and can we predict them *before* calibration, using only resting EEG and profile data?

## Status

- [x] Set up the environment
- [x] Load the data and check shapes, labels, channels and run order
- [ ] Trial split, channel sets and Euclidean alignment, with tests
- [ ] CSP + SVM and Riemannian + logistic regression
- [ ] EEGNet: pretrain and fine-tune
- [ ] Results: heatmaps, minimum-needed table, low performers
- [ ] Second question: predict low performers

## Data

[Dreyer2023](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Dreyer2023.html), loaded with MOABB.

| | |
|---|---|
| People | 87 |
| Task | Imagine moving the left or right hand |
| Signal | 27 EEG channels, 512 Hz, band-pass filtered at 8-30 Hz |
| Trials | 240 per person: 6 runs of 40, half left and half right |
| Resting EEG | About 3 minutes with eyes open and 3 with eyes closed (checked for subjects 1-20) |
| Profile data | Questionnaires for all 87 people, with some missing answers |

**Known limitations**

- Runs 1-2 had fake feedback and runs 3-6 had real feedback, so conditions change within the calibration trials.
- **Subject 59** (A59 in the paper) has no runs 5-6, so they are not used as a test person.
- **Subject 13** has a wrong run 6 file, a copy of subject 14's run 3. `load_subject` leaves it out. This person then has only 40 trials for testing instead of 80.

## Experiment

**Leave one person out:** train on everyone else, test on the person left out, and repeat for each test person.

**Split of the test person's trials, in recording order**

| Trials | Runs | Use |
|---|---|---|
| First 160 | 1-4 | Calibration pool |
| Last 80 | 5-6 | Test set, never used for training, alignment or choosing settings |

**What we vary**

| | Values |
|---|---|
| Calibration trials | 0, 10, 20, 40, 80, 160 (always the first ones) |
| Channels | 9, 16 or 27 |
| Model | CSP + SVM, Riemannian + logistic regression, EEGNet |

This gives 54 combinations per test person. Models are retrained for each channel set. The sets are nested:

- **CH9:** FC3, FCz, FC4, C3, Cz, C4, CP3, CPz, CP4
- **CH16:** CH9 + FC1, FC2, C1, C2, CP1, CP2, Pz
- **CH27:** all channels

**Models**

1. **CSP + RBF-SVM:** CSP log-variance features and a support vector machine.
2. **Riemannian + logistic regression:** covariance matrices (OAS), tangent space, logistic regression.
3. **EEGNet-8,2:** a small neural network, pretrained on the training people and fine-tuned on the test person's calibration trials.

For models 1 and 2, the plan is to add the calibration trials to the training set and refit.

**Euclidean alignment** makes people's signals more comparable before training. Each training person is aligned using all their trials. The test person's alignment uses only their calibration trials. With 0 calibration trials, nobody is aligned.

**How we judge the results**

- **Minimum needed:** the cheapest combination within 3 percentage points of the full setup (160 trials, 27 channels).
- **Low performer:** below 70% accuracy with the full setup.
- **Above chance:** at least 48 of 80 test trials correct (60%, p < .05).

**Second question:** a small logistic regression with 3-5 features known before the task, such as resting power at C3/C4 and questionnaire answers. It is tested by leaving one person out and compared with simple baselines.

## Folders

| Folder | Contents |
|---|---|
| `src/` | Reusable code. So far: `data.py` (loading) |
| `notebooks/` | Exploring and checking. So far: `01_look_at_data.ipynb` |
| `results/` | CSV files: `model, channels, trials, person, accuracy` (empty for now) |
| `figures/` | Plots for the slides |

## How to run

Developed with Python 3.10. From this folder, in Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install moabb==1.5.0 mne==1.12.1 numpy==2.2.6 pandas==2.3.3 matplotlib==3.10.9 ipykernel
```

This is enough for the code so far. The models will also need `scikit-learn`, `pyriemann`, `torch` and `braindecode`.

Open `notebooks/01_look_at_data.ipynb` in VS Code, choose the `.venv` kernel and run all cells. The data is not in this repository: each person is downloaded to `mne_data` in your home folder the first time you load them (about 150 MB each).

To load one person in a new notebook:

```python
import sys
sys.path.append("../src")

from data import load_subject

X, y, meta = load_subject(1)
```

- `X`: the signals, as (trials, channels, time samples), in recording order
- `y`: `left_hand` or `right_hand` for each trial
- `meta`: the person, session and run of each trial

## Reference

Dreyer, P., Roc, A., Pillette, L., Rimbert, S., & Lotte, F. (2023). A large EEG database with users' profile information for motor imagery brain-computer interface research. *Scientific Data*. https://doi.org/10.1038/s41597-023-02445-z

The dataset is shared under the CC BY 4.0 license.
