"""Audio preprocessing and augmentation used by the training dataset."""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
MAX_SECONDS = 30
NOISE_PROBABILITY = 0.3
STRETCH_PROBABILITY = 0.3
NOISE_SIGMA = 0.003
STRETCH_RANGE = (0.9, 1.1)


def cap_duration(
    audio: np.ndarray, max_seconds: int = MAX_SECONDS, sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """Truncate audio to at most ``max_seconds`` (Whisper's window)."""
    if max_seconds <= 0:
        raise ValueError("max_seconds must be positive")
    return audio[: max_seconds * sample_rate]


def add_gaussian_noise(
    audio: np.ndarray, sigma: float = NOISE_SIGMA, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Add zero-mean Gaussian noise, keeping float32 dtype."""
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    generator = rng if rng is not None else np.random.default_rng()
    noise = generator.normal(0.0, sigma, audio.shape)
    return (audio + noise).astype(np.float32)


def time_stretch(audio: np.ndarray, rate: float) -> np.ndarray:
    """Time-stretch audio by ``rate`` (>1 speeds up). Requires librosa."""
    if rate <= 0:
        raise ValueError("rate must be positive")
    import librosa

    return librosa.effects.time_stretch(audio, rate=rate)


def augment(
    audio: np.ndarray,
    rng: np.random.Generator | None = None,
    noise_probability: float = NOISE_PROBABILITY,
    stretch_probability: float = STRETCH_PROBABILITY,
) -> np.ndarray:
    """Randomly apply noise and time-stretch augmentations."""
    generator = rng if rng is not None else np.random.default_rng()
    if generator.random() < noise_probability:
        audio = add_gaussian_noise(audio, rng=generator)
    if generator.random() < stretch_probability:
        rate = generator.uniform(*STRETCH_RANGE)
        audio = time_stretch(audio, rate)
    return audio


def preprocess_audio(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    trim_top_db: float | None = 20,
    max_seconds: int = MAX_SECONDS,
) -> np.ndarray:
    """Trim leading/trailing silence and cap the clip length."""
    if trim_top_db is not None:
        import librosa

        audio, _ = librosa.effects.trim(audio, top_db=trim_top_db)
    return cap_duration(audio, max_seconds=max_seconds, sample_rate=sample_rate)
