"""Tests for loading, splitting and channel sets, with 5 real people."""
import numpy as np
import pytest

from alignment import align_test_person
from cache import load_cached
from config import CH9, CH16, CH27, SUBJECTS, TEST_SUBJECTS, TRIAL_COUNTS
from data import first_trials, load_for_models, load_subject, pick_channels, split_trials


@pytest.fixture(scope="module", params=[1, 2, 3, 4, 5])
def person(request):
    return request.param, *load_for_models(request.param)


def test_settings():
    assert (len(CH9), len(CH16), len(CH27)) == (9, 16, 27)
    assert set(CH9) < set(CH16) < set(CH27) and len(set(CH27)) == 27
    assert len(TEST_SUBJECTS) == 84
    assert set(SUBJECTS) - set(TEST_SUBJECTS) == {13, 40, 59}


def test_shape_and_type(person):
    _, X, y, meta = person
    assert X.shape[:2] == (240, 27) and X.shape[2] in (640, 641)   # 5 s at 128 Hz
    assert X.dtype == np.float32 and np.isfinite(X).all()
    assert len(y) == len(meta) == 240


def test_window(person):
    """The experiments must get seconds 1-5, without the reaction to the arrow."""
    number, X, y, _ = person
    X_window, y_window, _ = load_cached(number)
    assert X_window.shape == (240, 27, 512)
    np.testing.assert_array_equal(X_window, X[..., 128:640])
    np.testing.assert_array_equal(y_window, y)


def test_split(person):
    _, X, y, meta = person
    X_pool, y_pool, X_test, y_test = split_trials(X, y, meta)
    # Exactly the first 160 and the last 80 trials, in the same order
    np.testing.assert_array_equal(X_pool, X[:160])
    np.testing.assert_array_equal(X_test, X[160:])
    np.testing.assert_array_equal(y_pool, y[:160])
    np.testing.assert_array_equal(y_test, y[160:])
    assert (y_test == "left_hand").sum() == 40
    for n in TRIAL_COUNTS:
        X_cal, y_cal = first_trials(X_pool, y_pool, n)
        assert len(X_cal) == len(y_cal) == n
        np.testing.assert_array_equal(X_cal, X[:n])


def test_alignment_works_for_every_size(person):
    """Even 10 trials with 27 channels must give a usable matrix."""
    _, X, y, meta = person
    for n_channels in (9, 16, 27):
        X_pool, y_pool, X_test, _ = split_trials(pick_channels(X, n_channels), y, meta)
        for n in TRIAL_COUNTS:
            X_cal, X_out = align_test_person(first_trials(X_pool, y_pool, n)[0], X_test)
            assert X_cal.shape == (n, n_channels, X.shape[2])
            assert np.isfinite(X_out).all()


def test_channels_are_the_right_ones():
    """Picking CH9 from 27 channels gives the same signals as loading only CH9."""
    X, _, _ = load_for_models(1)
    direct, _, _ = load_subject(1, channels=CH9, resample=128)
    np.testing.assert_allclose(pick_channels(X, 9), direct, atol=1e-3)


def test_subject_13_cannot_be_the_test_person():
    X, y, meta = load_for_models(13)
    assert len(X) == 200
    with pytest.raises(ValueError, match="cannot be a test person"):
        split_trials(X, y, meta)
