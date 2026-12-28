"""Euclidean alignment (He & Wu, 2020): make people's signals more comparable.

Each person's trials are multiplied by one matrix, so that their average
covariance becomes the identity matrix. No labels are used.

Rules in this project:
- Training person: the matrix comes from all their trials.
- Test person: the matrix comes ONLY from their N calibration trials.
- N = 0: nobody is aligned, so use the training people without alignment too.

Pick the channels BEFORE aligning, because the matrix depends on the channels.
"""

import numpy as np


def alignment_matrix(X):
    """Compute R^(-1/2), where R is the average covariance of the trials in X.

    X has shape (trials, channels, time samples).
    """
    if len(X) == 0:
        raise ValueError("At least one trial is needed to compute the alignment")
    X = np.asarray(X, dtype=np.float64)          # more precise than float32
    R = np.mean(X @ X.transpose(0, 2, 1), axis=0) / X.shape[2]

    # Inverse square root, from the eigenvalues of R
    values, vectors = np.linalg.eigh(R)
    if values.min() <= 1e-10 * values.max():
        raise ValueError("The covariance cannot be inverted (flat or duplicated channel?)")
    return (vectors / np.sqrt(values)) @ vectors.T


def apply_alignment(X, matrix):
    """Multiply every trial in X by the alignment matrix."""
    return (matrix @ X).astype(np.float32)


def align_training_person(X):
    """Align one training person, using all their trials."""
    return apply_alignment(X, alignment_matrix(X))


def align_test_person(X_cal, X_test):
    """Align the test person, using only their calibration trials.

    With 0 calibration trials, both arrays are returned without any change.
    """
    if len(X_cal) == 0:
        return X_cal, X_test
    matrix = alignment_matrix(X_cal)             # X_test is never used here
    return apply_alignment(X_cal, matrix), apply_alignment(X_test, matrix)
