import numpy as np
import pytest

from bengali_asr.metrics import (
    IGNORE_INDEX,
    compute_error_rates,
    normalize_texts,
    restore_padding,
)


def test_restore_padding_replaces_ignore_index():
    labels = np.array([[5, 6, IGNORE_INDEX], [7, IGNORE_INDEX, IGNORE_INDEX]])

    restored = restore_padding(labels, pad_token_id=0)

    np.testing.assert_array_equal(restored, np.array([[5, 6, 0], [7, 0, 0]]))


def test_restore_padding_does_not_mutate_input():
    labels = np.array([[IGNORE_INDEX]])

    restore_padding(labels, pad_token_id=1)

    assert labels[0][0] == IGNORE_INDEX


def test_normalize_texts_strips_whitespace():
    assert normalize_texts(["  ভাল ", "\tমন্দ\n"]) == ["ভাল", "মন্দ"]


def test_compute_error_rates_is_zero_for_exact_match():
    scores = compute_error_rates([" আমি ভাল আছি"], ["আমি ভাল আছি "])

    assert scores == {"wer": 0.0, "cer": 0.0}


def test_compute_error_rates_counts_substitutions():
    scores = compute_error_rates(["আমি খারাপ আছি"], ["আমি ভাল আছি"])

    assert scores["wer"] == pytest.approx(1 / 3, abs=1e-4)
    assert 0 < scores["cer"] <= 1


def test_compute_error_rates_rounds_to_requested_digits():
    scores = compute_error_rates(["a b c"], ["a b d"], digits=2)

    assert scores["wer"] == 0.33


def test_compute_error_rates_rejects_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        compute_error_rates(["a"], ["a", "b"])


def test_compute_error_rates_rejects_empty_batch():
    with pytest.raises(ValueError, match="empty batch"):
        compute_error_rates([], [])
