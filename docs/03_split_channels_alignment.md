# Step 3: trial split, channel sets and alignment

What each piece does and why. The code is in `src/config.py`, `src/data.py` and `src/alignment.py`.

## 1. Trial split

We pretend the test person is a new user. In real life, you calibrate first and use the BCI afterwards, so we split by time and never shuffle:

- **First 160 trials (runs 1-4):** the calibration pool. For N = 20, the model sees only the first 20.
- **Last 80 trials (runs 5-6):** the test set. The model never sees them before the final accuracy is measured.

A test person needs all 160 + 80 trials. Subjects 13 (no valid run 6), 40 (run 3 was cut short, 8 trials missing) and 59 (no runs 5-6) don't have them, so they can't be test people. That leaves 84. They can still be training people.

## 2. Channel sets

Fewer channels mean a faster setup. CH9 is inside CH16, and CH16 is inside CH27, so going up only adds electrodes. The smaller sets keep the electrodes over the hand areas of the brain (around C3 and C4).

## 3. Euclidean alignment

**Problem:** the same brain activity looks different in each person, because heads, electrode positions and signal strength differ. A model trained on other people then struggles with a new person.

**Idea:** the *covariance* describes how strong each channel is and how channels move together. For each person, we compute the average covariance, R, and multiply all their trials by R^(-1/2). After that, everyone's average covariance is the same (the identity matrix).

It needs no labels, only signals.

**Avoiding a leak:** the test person's matrix comes only from their N calibration trials. If we used the test trials too, we would be using information a real BCI would not have yet. A test in `tests/test_alignment.py` changes the test trials and checks that the matrix stays the same.

**With N = 0** there is nothing to compute the matrix from, so nobody is aligned, including the training people.

## Keep in mind

- **From 0 to 10 trials, two things change:** the model gets labelled trials *and* alignment starts. An accuracy jump there can come from either one.
- **Small N gives a rough matrix.** With 10 trials and 27 channels, the covariance is estimated from little data.
- **Order matters:** pick channels first, then align.

## Run the tests

From the `bci-calibration` folder, with `.venv` active:

```powershell
python -m pytest tests
```
