import numpy as np
import pytest

from bengali_asr.audio import (
    MAX_SECONDS,
    SAMPLE_RATE,
    add_gaussian_noise,
    augment,
    cap_duration,
    preprocess_audio,
    time_stretch,
)


def test_cap_duration_truncates_long_audio():
    audio = np.ones(35 * SAMPLE_RATE, dtype=np.float32)

    capped = cap_duration(audio)

    assert capped.shape[0] == MAX_SECONDS * SAMPLE_RATE


def test_cap_duration_leaves_short_audio_untouched():
    audio = np.arange(1000, dtype=np.float32)

    np.testing.assert_array_equal(cap_duration(audio), audio)


def test_cap_duration_rejects_non_positive_max_seconds():
    with pytest.raises(ValueError, match="max_seconds"):
        cap_duration(np.zeros(10), max_seconds=0)


def test_add_gaussian_noise_is_reproducible_and_float32():
    audio = np.zeros(64, dtype=np.float32)

    first = add_gaussian_noise(audio, rng=np.random.default_rng(0))
    second = add_gaussian_noise(audio, rng=np.random.default_rng(0))

    assert first.dtype == np.float32
    np.testing.assert_array_equal(first, second)
    assert np.abs(first).mean() > 0


def test_add_gaussian_noise_with_zero_sigma_is_identity():
    audio = np.linspace(-1, 1, 32, dtype=np.float32)

    np.testing.assert_allclose(add_gaussian_noise(audio, sigma=0.0), audio)


def test_add_gaussian_noise_rejects_negative_sigma():
    with pytest.raises(ValueError, match="sigma"):
        add_gaussian_noise(np.zeros(4), sigma=-1e-3)


def test_augment_applies_nothing_when_probabilities_are_zero():
    audio = np.linspace(-1, 1, 128, dtype=np.float32)

    result = augment(
        audio,
        rng=np.random.default_rng(1),
        noise_probability=0.0,
        stretch_probability=0.0,
    )

    np.testing.assert_array_equal(result, audio)


def test_augment_applies_time_stretch_when_probability_is_one():
    audio = np.sin(np.linspace(0, 40 * np.pi, 8192)).astype(np.float32)

    result = augment(
        audio,
        rng=np.random.default_rng(3),
        noise_probability=0.0,
        stretch_probability=1.0,
    )

    assert result.shape != audio.shape


def test_augment_changes_audio_when_always_applied():
    audio = np.linspace(-1, 1, 4096, dtype=np.float32)

    result = augment(
        audio,
        rng=np.random.default_rng(1),
        noise_probability=1.0,
        stretch_probability=0.0,
    )

    assert not np.array_equal(result, audio)
    assert result.shape == audio.shape


def test_time_stretch_changes_length():
    audio = np.sin(np.linspace(0, 40 * np.pi, 8192)).astype(np.float32)

    faster = time_stretch(audio, rate=1.1)
    slower = time_stretch(audio, rate=0.9)

    assert faster.shape[0] < audio.shape[0] < slower.shape[0]


def test_time_stretch_rejects_non_positive_rate():
    with pytest.raises(ValueError, match="rate"):
        time_stretch(np.zeros(16), rate=0.0)


def test_preprocess_audio_trims_silence_and_caps_length():
    speech = np.sin(np.linspace(0, 200 * np.pi, 40 * SAMPLE_RATE)).astype(np.float32)
    padded = np.concatenate([np.zeros(SAMPLE_RATE, dtype=np.float32), speech])

    processed = preprocess_audio(padded)

    assert processed.shape[0] == MAX_SECONDS * SAMPLE_RATE
    # leading silence is dropped up to librosa's frame boundary
    assert np.abs(processed[:SAMPLE_RATE]).max() > 0


def test_preprocess_audio_removes_leading_silence():
    speech = np.sin(np.linspace(0, 20 * np.pi, SAMPLE_RATE)).astype(np.float32)
    padded = np.concatenate([np.zeros(SAMPLE_RATE, dtype=np.float32), speech])

    processed = preprocess_audio(padded)

    assert processed.shape[0] < padded.shape[0]


def test_preprocess_audio_can_skip_trimming():
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)

    processed = preprocess_audio(audio, trim_top_db=None)

    assert processed.shape[0] == SAMPLE_RATE
