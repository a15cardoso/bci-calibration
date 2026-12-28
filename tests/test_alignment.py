"""Tests for Euclidean alignment, with made-up signals (fast)."""
import numpy as np
import pytest

from alignment import align_test_person, align_training_person


def fake_trials(n, seed=0, channels=9):
    """Random trials whose channels are mixed together, like real EEG."""
    rng = np.random.default_rng(seed)
    mix = np.random.default_rng(99).normal(size=(channels, channels))
    return (mix @ rng.normal(size=(n, channels, 641))).astype(np.float32)


def mean_cov(X):
    return np.mean(X @ X.transpose(0, 2, 1), axis=0) / X.shape[2]


def test_average_covariance_becomes_identity():
    aligned = align_training_person(fake_trials(40))
    np.testing.assert_allclose(mean_cov(aligned), np.eye(9), atol=1e-3)
    assert aligned.dtype == np.float32


def test_test_trials_do_not_influence_the_alignment():
    """No leak: changing or removing test trials must not change anything else."""
    cal, test = fake_trials(10, 1), fake_trials(80, 2)
    cal_a, test_a = align_test_person(cal, test)
    changed = test.copy()
    changed[1:] *= 100                            # change every test trial but the first
    cal_b, test_b = align_test_person(cal, changed)
    np.testing.assert_array_equal(cal_a, cal_b)
    np.testing.assert_array_equal(test_a[0], test_b[0])


def test_zero_trials_means_no_alignment():
    test = fake_trials(80)
    cal_out, test_out = align_test_person(test[:0], test)
    assert len(cal_out) == 0
    np.testing.assert_array_equal(test_out, test)


def test_flat_channel_gives_a_clear_error():
    X = fake_trials(10)
    X[:, 3] = 0
    with pytest.raises(ValueError, match="cannot be inverted"):
        align_training_person(X)
