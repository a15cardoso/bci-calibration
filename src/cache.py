"""Save each person's prepared signals to disk, so they load much faster next time."""

import os

import numpy as np
import pandas as pd

from config import CACHE
from data import load_for_models


def load_cached(subject_id):
    """Same result as load_for_models, but read from the cache folder when possible."""
    signals = CACHE / f"sub-{subject_id:02d}_X.npy"
    info = CACHE / f"sub-{subject_id:02d}_info.csv"

    if not signals.exists():
        X, y, meta = load_for_models(subject_id)
        CACHE.mkdir(parents=True, exist_ok=True)
        meta.assign(label=y).to_csv(info, index=False)
        # Write under a temporary name first: a crash can't leave half a file behind
        temporary = CACHE / f"sub-{subject_id:02d}_X.tmp.npy"
        np.save(temporary, X)
        os.replace(temporary, signals)

    meta = pd.read_csv(info, dtype={"session": str})
    y = meta.pop("label").to_numpy(dtype=str)
    return np.load(signals), y, meta
