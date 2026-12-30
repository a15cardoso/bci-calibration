"""Make the plots and tables from the results file.

From the bci-calibration folder:

    python src/make_figures.py                                # the newest classic results
    python src/make_figures.py results/previous/classic.csv   # the first results (seconds 0-5)
    python src/make_figures.py results/eegnet_layers_1-5s.csv # the three EEGNet versions
    python src/make_figures.py results/classic_1-5s.csv results/eegnet_layers_1-5s.csv

The last one puts the three types of model together (EEGNet with all layers), in all_models_1-5s/.

Each results file gets its own folder in figures/ and results/. Only classic.csv, the
first one, has its plots directly in figures/ and its tables in results/tables/
(the tables made before the rerun are in results/previous/tables/).

It can be run while the experiment is still going: it uses the people finished
so far, and writes how many there are on every plot. It only reads accuracies
and does not train anything.
"""

import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                  # save plots to files, without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from scipy import stats

from config import CHANNEL_SETS, N_TEST, PROJECT, RESULTS, TEST_SUBJECTS, TRIAL_COUNTS, WINDOW_NAME

FULL_TRIALS, FULL_CHANNELS = max(TRIAL_COUNTS), max(CHANNEL_SETS)
CLOSE_ENOUGH = 3      # "minimum needed": within 3 points of the full setup
LOW = 70              # low performer: below 70% with the full setup
CHANCE_LIMIT = 60     # 48 of 80 correct: above chance at p < .05

# The three EEGNet versions differ in the layers that are fine-tuned (see eegnet_layers.py)
NAMES = {"csp_svm": "CSP + SVM", "riemann_lr": "Riemannian + LR", "eegnet": "EEGNet, all layers",
         "eegnet_last": "EEGNet, last layer", "eegnet_first": "EEGNet, first layer"}
COLORS = {"csp_svm": "#257de0", "riemann_lr": "#f47230", "eegnet": "#00b894",
          "eegnet_last": "#6c3fc5", "eegnet_first": "#d6457f"}
MAIN_MODELS = ["csp_svm", "riemann_lr", "eegnet"]      # shown when several files are given
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
INK, GRAY = "#191919", "#666666"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 11, "axes.titlesize": 12, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
    "text.color": INK, "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY,
    "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True, "savefig.dpi": 200,
})


def mean_and_ci(values):
    """Mean and half-width of the 95% confidence interval across people."""
    values = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.975, len(values) - 1) * stats.sem(values) if len(values) > 1 else np.nan
    return values.mean(), half


def reference_line(ax, value, text=None, below=False):
    """Dashed horizontal line, with its name at the left edge of the plot."""
    ax.axhline(value, color=GRAY, lw=1.5, ls=(0, (4, 3)), zorder=1)
    if text:
        ax.annotate(text, (0.01, value), xycoords=("axes fraction", "data"),
                    xytext=(0, -4 if below else 4), textcoords="offset points",
                    color=GRAY, fontsize=9, va="top" if below else "bottom")


def plot_lines(df, models, note, folder):
    """Accuracy for each number of calibration trials. One panel per channel set."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True, layout="constrained")
    x = np.arange(len(TRIAL_COUNTS))
    for ax, channels in zip(axes, CHANNEL_SETS):
        for k, model in enumerate(models):
            part = df[(df.model == model) & (df.channels == channels)]
            ci = [mean_and_ci(part[part.trials == n].accuracy) for n in TRIAL_COUNTS]
            mean, half = np.array(ci).T
            shift = (k - (len(models) - 1) / 2) * 0.12      # so the error bars don't overlap
            ax.errorbar(x + shift, mean, yerr=half, color=COLORS[model], lw=2, marker="o", ms=7,
                        mec="white", mew=1.2, elinewidth=1.2, label=NAMES[model])
        reference_line(ax, 50, "chance: 50%" if channels == min(CHANNEL_SETS) else None, below=True)
        ax.set_xticks(x, TRIAL_COUNTS)
        ax.set_title(f"{channels} channels")
        ax.set_xlabel("Calibration trials")
    axes[0].set_ylabel("Accuracy (%)")
    if len(models) <= 2:
        axes[0].legend(frameon=False, loc="upper left")
    else:                                   # a longer legend goes in the space above chance
        axes[0].legend(frameon=False, loc="center left", bbox_to_anchor=(0, 0.22))
    fig.suptitle(f"Accuracy and calibration size (mean, 95% CI) - {note}", x=0.01, ha="left")
    fig.savefig(folder / "03_accuracy_by_trials.png")
    plt.close(fig)


def plot_heatmaps(df, models, note, folder):
    """Mean accuracy for every combination of trials and channels."""
    grids = [df[df.model == m].pivot_table(index="channels", columns="trials", values="accuracy")
             for m in models]
    low, high = min(g.min().min() for g in grids), max(g.max().max() for g in grids)
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 3), layout="constrained")
    for ax, model, grid in zip(np.atleast_1d(axes), models, grids):
        grid = grid.sort_index(ascending=False)            # 27 channels at the top
        ax.imshow(grid, cmap=BLUES, vmin=low, vmax=high, aspect="auto")
        for (i, j), value in np.ndenumerate(grid.to_numpy()):
            dark = (value - low) / (high - low) > 0.55
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", color="white" if dark else INK)
        ax.set_xticks(range(grid.shape[1]), grid.columns)
        ax.set_yticks(range(grid.shape[0]), grid.index)
        # White gaps between the cells
        ax.set_xticks(np.arange(-0.5, grid.shape[1]), minor=True)
        ax.set_yticks(np.arange(-0.5, grid.shape[0]), minor=True)
        ax.grid(False)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(NAMES[model])
        ax.set_xlabel("Calibration trials")
        ax.set_ylabel("Channels")
    fig.suptitle(f"Mean accuracy (%) - {note}", x=0.01, ha="left")
    fig.savefig(folder / "03_heatmaps.png")
    plt.close(fig)


def plot_people(full, models, note, folder):
    """Accuracy of every person with the full setup, from lowest to highest."""
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 4), sharey=True,
                             layout="constrained")
    for ax, model in zip(np.atleast_1d(axes), models):
        values = full[model].sort_values().to_numpy()
        ax.scatter(range(1, len(values) + 1), values, s=38, color=COLORS[model],
                   edgecolor="white", lw=0.8, zorder=3)
        reference_line(ax, LOW, f"low performer: below {LOW}%")
        reference_line(ax, CHANCE_LIMIT, f"above chance: from {CHANCE_LIMIT}%")
        ax.set_title(f"{NAMES[model]}: {(values < LOW).sum()} of {len(values)} below {LOW}%")
        ax.set_xlabel("People, from lowest to highest")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(min(35, values.min() - 3), 102)
    np.atleast_1d(axes)[0].set_ylabel("Accuracy (%)")
    fig.suptitle(f"Each person with {FULL_TRIALS} trials and {FULL_CHANNELS} channels - {note}",
                 x=0.01, ha="left")
    fig.savefig(folder / "03_people.png")
    plt.close(fig)


def minimum_needed(df, models):
    """Cheapest setup within 3 points of the full setup, for each model.

    "Cheapest" needs an order. Here: fewest trials first, then fewest channels.
    The table also gives the fewest trials for each channel set separately.
    """
    rows = []
    for model in models:
        grid = df[df.model == model].groupby(["trials", "channels"]).accuracy.mean()
        full = grid[FULL_TRIALS, FULL_CHANNELS]
        enough = grid[grid >= full - CLOSE_ENOUGH].sort_index()     # by trials, then channels
        trials, channels = enough.index[0]
        row = {"model": NAMES[model], "full setup (%)": full, "minimum trials": trials,
               "minimum channels": channels, "accuracy there (%)": enough.iloc[0]}
        for c in CHANNEL_SETS:
            options = [t for t, ch in enough.index if ch == c]
            row[f"trials needed with {c} ch"] = min(options) if options else "not reached"
        rows.append(row)
    return pd.DataFrame(rows).round(1)


def low_performers(df, full, models):
    """How many people are low performers, and how much calibration helps each group."""
    rows = []
    for model in models:
        low = full.index[full[model] < LOW]
        part = df[(df.model == model) & (df.channels == FULL_CHANNELS)]
        means = part.assign(low=part.person.isin(low)).groupby(["low", "trials"]).accuracy.mean()
        rows.append({"model": NAMES[model], "people": len(full), "low performers": len(low),
                     "low (%)": 100 * len(low) / len(full),
                     "above chance": int((full[model] >= CHANCE_LIMIT).sum()),
                     "low: 0 trials": means.get((True, 0)),
                     "low: 160 trials": means.get((True, FULL_TRIALS)),
                     "others: 0 trials": means.get((False, 0)),
                     "others: 160 trials": means.get((False, FULL_TRIALS))})
    return pd.DataFrame(rows).round(1)


def main():
    paths = [Path(p) for p in sys.argv[1:]] or [RESULTS / f"classic_{WINDOW_NAME}.csv"]
    path = paths[0]
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if len(paths) > 1:                     # several files: compare the three types of model
        assert all(p.stem.endswith(WINDOW_NAME) and not p.stem.startswith("check") for p in paths), \
            f"Only full runs with seconds {WINDOW_NAME} can be compared"
        df = df[df.model.isin(MAIN_MODELS)].copy()
        path = RESULTS / f"all_models_{WINDOW_NAME}.csv"      # only gives the name of the folders
        people = df.groupby("model").person.agg(frozenset)
        assert people.nunique() == 1, "The models were not tested on the same people"
    df["accuracy"] *= 100
    models = [m for m in NAMES if m in set(df.model)]

    # Every person must have the whole grid, once
    n_people = df.person.nunique()
    cells = len(models) * len(CHANNEL_SETS) * len(TRIAL_COUNTS)
    assert len(df) == n_people * cells, "Some results are missing or repeated"
    assert not df.duplicated(["model", "channels", "trials", "person"]).any()

    # Each file has its own folder, so new plots never replace older ones
    is_check = path.stem.startswith("check")
    is_first = path.stem == "classic"
    figures = PROJECT / "figures" / ("" if is_first else path.stem)
    tables = RESULTS / ("tables" if is_first else path.stem)
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    window = WINDOW_NAME if path.stem.endswith(WINDOW_NAME) else "0-5s"
    note = f"seconds {window[:-1]}, {n_people} people"
    if is_check:
        note += " (code check only)"
    elif n_people < len(TEST_SUBJECTS):
        note += f" of {len(TEST_SUBJECTS)}, preliminary"

    full = df[(df.trials == FULL_TRIALS) & (df.channels == FULL_CHANNELS)]
    full = full.pivot(index="person", columns="model", values="accuracy")

    plot_lines(df, models, note, figures)
    plot_heatmaps(df, models, note, figures)
    plot_people(full, models, note, figures)
    needed, low = minimum_needed(df, models), low_performers(df, full, models)
    needed.to_csv(tables / "minimum_needed.csv", index=False)
    low.to_csv(tables / "low_performers.csv", index=False)

    print(f"=== {note} ({N_TEST} test trials each) ===")
    print("\nMinimum needed\n" + needed.T.to_string(header=False))
    print("\nLow performers\n" + low.T.to_string(header=False))
    if len(models) > 1:
        print()
        for a, b in combinations(models, 2):
            mean, half = mean_and_ci(full[b] - full[a])
            print(f"{NAMES[b]} minus {NAMES[a]}, full setup: {mean:+.1f} points (95% CI +/- {half:.1f})")
        print(f"Low performers with all {len(models)} models: {(full[models] < LOW).all(axis=1).sum()}")
    print("\nGain from 160 instead of 0 trials, 27 channels, and 0 -> 10 trials:")
    for m in models:
        wide = df[(df.model == m) & (df.channels == 27)].pivot(index="person", columns="trials", values="accuracy")
        for x, y in ((0, 160), (0, 10), (10, 160)):
            mean, half = mean_and_ci(wide[y] - wide[x])
            print(f"  {NAMES[m]:16s} {x:>3} -> {y:<3}: {mean:+.1f} (+/- {half:.1f})")


if __name__ == "__main__":
    main()
