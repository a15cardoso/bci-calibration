# Step 5: EEGNet

The code is in `src/eegnet.py` (the network and its training) and `src/run_eegnet.py` (the experiment).

## What EEGNet is

A small neural network made for EEG. It learns its own features from the signals instead of using covariances:

1. **Time filters (8):** learn which rhythms matter.
2. **Spatial filters (2 for each time filter):** learn which channels matter. This is similar to CSP.
3. **A second, smaller time step** and a final layer that chooses left or right.

With 27 channels it has only 2,050 weights, which is tiny for a neural network.

## What happens for each test person

1. **Pretrain** on all the other people.
2. **Align** the test person using only their first N trials.
3. **Fine-tune:** continue training on those N trials. All layers can change. Each N starts again from the same pretrained network.
4. Measure accuracy on the last 80 trials.

With N = 0 there is no alignment and no fine-tuning, so it needs its own pretrained network. In total: 3 channel sets x 2 (with and without alignment) = 6 pretrainings per person.

## Difference from the classic models

The classic models add the N trials to about 20,000 others. EEGNet trains on the N trials alone after pretraining, so they have more weight.

## Settings

| | Pretraining | Fine-tuning |
|---|---|---|
| Epochs (times it sees every trial) | 30 | 30 |
| Learning rate | 0.001 | 0.0005 |
| Batch size | 64 | 16 |

**These are first guesses, not tuned.** Before the full run, choose them with subjects 13, 40 and 59. They are never test people, so this can't leak.

## Warning: EEGNet reads the reaction to the arrow

In the 5-person check (`results/previous/check_eegnet_5people.csv`), EEGNet reached 90% with 160 trials and 27 channels. The classic models reached 60-68%. This is **not** a real advantage and must not be reported as one.

Our trials start exactly when the arrow appears. EEGNet can see the *shape* of the signal, so it learns the brain's reaction to seeing a left or right arrow. This probably includes a visual response, because it is strongest at the back electrodes P3 and P4.

Accuracy with 160 trials and 27 channels, trained on 4 people:

| Subject | Whole trial (0-5 s) | Only the first second | Without the first second |
|---|---|---|---|
| 4 | 87.5% | 88.8% | 55.0% |
| 5 | 100% | 98.8% | 62.5% |

The classic models hardly change without the first second in the same 5 people (CSP 60.0 to 59.7%, Riemannian 67.5 to 67.5%). It is not a leak between training and test trials: no trial appears twice, and with shuffled labels EEGNet falls to chance.

**Decision (28 Dec 2026):** all three models use only seconds 1-5 (`WINDOW` in `src/config.py`). New result files have `1-5s` in their name. Files without it used the whole trial.

## Keep in mind

- **Scaling:** signals are divided by one number computed from the training people only.
- **Normalisation layers:** their stored averages stay fixed during fine-tuning, because 10 trials are too few to estimate them again.
- **Randomness:** the network starts from random weights. The seed is fixed for each person, but another seed would give slightly different accuracies.

## How to run it

```powershell
python src/run_eegnet.py --people 5 --workers 4    # quick check
python src/run_eegnet.py                           # everyone (needs a GPU)
```
