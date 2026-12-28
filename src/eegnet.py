"""EEGNet: a small neural network for EEG (Lawhern et al., 2018), version 8,2.

Two steps for each test person:

1. pretrain():  learn from the training people.
2. fine_tune(): continue on the test person's N calibration trials (all layers).

The settings below are first guesses and are NOT tuned. Before the full run, choose
them with subjects 13, 40 and 59: they are never test people, so nothing leaks.
"""

import copy

import moabb.datasets
import numpy as np
import torch

# braindecode 1.2 looks for a dataset name that newer MOABB versions renamed.
# We only need the network, so giving MOABB the old name back is enough.
if not hasattr(moabb.datasets, "BNCI2014001"):
    moabb.datasets.BNCI2014001 = moabb.datasets.BNCI2014_001
from braindecode.models import EEGNet  # noqa: E402

from config import RESAMPLE, WINDOW  # noqa: E402

CLASSES = np.array(["left_hand", "right_hand"])
N_TIMES = (WINDOW[1] - WINDOW[0]) * RESAMPLE      # 4 s at 128 samples per second = 512

PRETRAIN = {"epochs": 30, "learning_rate": 1e-3, "batch_size": 64}
FINE_TUNE = {"epochs": 30, "learning_rate": 5e-4, "batch_size": 16}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"      # use a GPU if there is one


def make_eegnet(n_channels):
    """A new EEGNet-8,2: 8 time filters, each with 2 spatial filters."""
    return EEGNet(n_chans=n_channels, n_outputs=2, n_times=N_TIMES,
                  F1=8, D=2, kernel_length=64, drop_prob=0.25)


def to_tensors(X, y):
    """Turn signals and left/right names into what PyTorch needs."""
    X = torch.from_numpy(np.asarray(X[..., :N_TIMES], dtype=np.float32))
    return X, torch.from_numpy((np.asarray(y) == CLASSES[1]).astype(np.int64))


def train(model, X, y, epochs, learning_rate, batch_size, seed, freeze_norm=False):
    """Train the model on X, y. One epoch = seeing every trial once, in random order."""
    torch.manual_seed(seed)                       # same seed, same result
    X, y = to_tensors(X, y)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        if freeze_norm:
            for layer in model.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.eval()
        for batch in torch.randperm(len(X)).split(batch_size):
            optimizer.zero_grad()
            loss = loss_function(model(X[batch].to(DEVICE)), y[batch].to(DEVICE))
            loss.backward()
            optimizer.step()
    return model


def pretrain(X, y, seed=0, **settings):
    """Train a new EEGNet on the training people. X has shape (trials, channels, time)."""
    torch.manual_seed(seed)                       # the starting weights are random too
    model = make_eegnet(X.shape[1]).to(DEVICE)
    return train(model, X, y, seed=seed, **{**PRETRAIN, **settings})


def fine_tune(model, X_cal, y_cal, seed=0, **settings):
    """Continue training on the test person's calibration trials.

    Works on a copy, so the pretrained model can be used again for the next N.
    The averages stored in the normalisation layers stay as they were in the training
    people, because 10 trials are too few to estimate them again.
    """
    return train(copy.deepcopy(model), X_cal, y_cal, seed=seed, freeze_norm=True,
                 **{**FINE_TUNE, **settings})


def predict(model, X):
    """Return left_hand or right_hand for each trial."""
    model.eval()
    X, _ = to_tensors(X, np.empty(len(X)))
    with torch.no_grad():
        scores = torch.cat([model(part.to(DEVICE)) for part in X.split(256)])
    return CLASSES[scores.argmax(1).cpu().numpy()]
