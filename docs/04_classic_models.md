# Step 4: the two classic models

The code is in `src/models.py` (the models), `src/cache.py` (saved signals) and `src/run_classic.py` (the experiment).

Both models start from the **covariance matrix** of each trial: a small table that says how strong each channel is and how the channels move together. Imagining a hand movement changes the strength of the signal over the opposite side of the brain, so the answer is in this table.

## CSP + SVM

1. **CSP** finds 6 mixtures of channels that differ most between left and right trials.
2. We take the log of the signal strength (variance) of each mixture. Now each trial is 6 numbers.
3. An **SVM** with an RBF kernel (a classifier that can draw curved borders) separates left from right.

## Riemannian + logistic regression

1. We compute covariances with **OAS**, which makes them more stable by pulling them slightly towards a simple matrix.
2. **Tangent space** turns each matrix into a normal list of numbers (378 with 27 channels).
3. **Logistic regression** separates left from right.

## What happens for each test person

1. Train on everyone else. The test person's trials are not included.
2. Align the test person using only their first N trials.
3. Add those N trials to the training set and train the model again.
4. Measure accuracy on the last 80 trials.

This is repeated for 6 trial counts x 3 channel sets x 2 models = 36 results per person.

We used common default settings and tuned nothing, so no choice was made by looking at test accuracy.

## Keep in mind

- **The N trials have little weight.** With 87 people, 10 new trials sit next to about 20,000 others. Most of the change with N may come from better alignment.
- **OAS and alignment interact.** Alignment makes matrices look more alike, and OAS then pulls harder. In subjects 1-5 the pull was mild (about 3-18% at the median) and no trial was erased, but keep it in mind if the Riemannian model does badly for someone.

## How to run it

From the `bci-calibration` folder, with `.venv` active:

```powershell
python src/run_classic.py --people 5    # quick check, about 1 minute
python src/run_classic.py               # everyone, overnight
```

Results are saved after each person. If the run stops, use the same command again and it continues. Plug in the laptop and turn off sleep mode first. Don't keep the CSV open in Excel while it runs.
