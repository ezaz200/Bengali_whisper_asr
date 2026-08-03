"""Shared utilities for the Bengali Whisper ASR notebook.

Everything the notebook needs more than once lives here: audio loading,
feature extraction, generation, decoding and metric computation.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import librosa
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 30
TRIM_TOP_DB = 20
LANGUAGE = "bengali"
TASK = "transcribe"
MAX_NEW_TOKENS = 225
LABEL_PAD_ID = -100


def load_audio(
    path: str,
    sample_rate: int = SAMPLE_RATE,
    trim_top_db: int | None = TRIM_TOP_DB,
    max_seconds: int | None = MAX_AUDIO_SECONDS,
) -> np.ndarray:
    """Load a file as mono audio, trim leading/trailing silence and cap its length."""
    audio, _ = librosa.load(path, sr=sample_rate, mono=True)
    if trim_top_db is not None:
        audio, _ = librosa.effects.trim(audio, top_db=trim_top_db)
    if max_seconds is not None:
        audio = audio[: max_seconds * sample_rate]
    return audio


def augment_audio(
    audio: np.ndarray,
    noise_prob: float = 0.3,
    noise_std: float = 0.003,
    stretch_prob: float = 0.3,
    stretch_range: tuple[float, float] = (0.9, 1.1),
) -> np.ndarray:
    """Randomly add gaussian noise and/or time-stretch a waveform."""
    if np.random.rand() < noise_prob:
        audio = (audio + np.random.normal(0, noise_std, audio.shape)).astype(np.float32)
    if np.random.rand() < stretch_prob:
        rate = np.random.uniform(*stretch_range)
        audio = librosa.effects.time_stretch(audio, rate=rate)
    return audio


def extract_features(processor, audio: np.ndarray, sample_rate: int = SAMPLE_RATE):
    """Log-Mel features for one waveform, shaped (n_mels, n_frames)."""
    return processor(
        audio, sampling_rate=sample_rate, return_tensors="pt"
    ).input_features[0]


def generate_ids(
    model,
    input_features: torch.Tensor,
    language: str = LANGUAGE,
    task: str = TASK,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> torch.Tensor:
    """Run Whisper generation with the Bengali transcription settings."""
    with torch.no_grad():
        return model.generate(
            input_features,
            language=language,
            task=task,
            max_new_tokens=max_new_tokens,
        )


def decode_batch(tokenizer, token_ids) -> list[str]:
    """Decode a batch of token ids into stripped text."""
    return [text.strip() for text in tokenizer.batch_decode(token_ids, skip_special_tokens=True)]


def decode_labels(tokenizer, label_ids) -> list[str]:
    """Decode label ids, restoring the padding token masked out with -100."""
    label_ids[label_ids == LABEL_PAD_ID] = tokenizer.pad_token_id
    return decode_batch(tokenizer, label_ids)


def compute_wer_cer(
    wer_metric,
    cer_metric,
    predictions: Sequence[str],
    references: Sequence[str],
    ndigits: int | None = 4,
) -> dict[str, float]:
    scores = {
        "wer": wer_metric.compute(predictions=predictions, references=references),
        "cer": cer_metric.compute(predictions=predictions, references=references),
    }
    if ndigits is None:
        return scores
    return {name: round(value, ndigits) for name, value in scores.items()}


def split_dataframe(df, test_size: float = 0.20, random_state: int = 42):
    """Split a dataframe into train/val/test with the index reset on each part."""
    train_df, temp = train_test_split(df, test_size=test_size, random_state=random_state)
    val_df, test_df = train_test_split(temp, test_size=0.50, random_state=random_state)
    return tuple(part.reset_index(drop=True) for part in (train_df, val_df, test_df))


class BengaliDataset(Dataset):
    """Waveform -> (log-Mel features, tokenized transcription) pairs."""

    def __init__(self, dataframe, processor, augment: bool = False):
        self.df = dataframe
        self.processor = processor
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]

        audio = load_audio(row["audio_path"])
        if self.augment:
            audio = augment_audio(audio)

        labels = self.processor.tokenizer(
            row["transcription"], return_tensors="pt"
        ).input_ids[0]

        return {
            "input_features": extract_features(self.processor, audio),
            "labels": labels,
        }


@dataclass
class SpeechCollator:
    processor: Any

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        input_features = torch.stack([f["input_features"] for f in features])

        label_list = [f["labels"] for f in features]
        max_len = max(lbl.shape[0] for lbl in label_list)
        padded = [
            torch.cat([lbl, torch.full((max_len - lbl.shape[0],), LABEL_PAD_ID, dtype=torch.long)])
            for lbl in label_list
        ]
        labels = torch.stack(padded)
        labels[labels == self.processor.tokenizer.pad_token_id] = LABEL_PAD_ID

        return {"input_features": input_features, "labels": labels}


def transcribe_file(model, processor, path: str, device=None) -> str:
    """Transcribe a single audio file end to end."""
    audio = load_audio(path)
    features = extract_features(processor, audio).unsqueeze(0)
    if device is not None:
        features = features.to(device)
    ids = generate_ids(model, features)
    return decode_batch(processor.tokenizer, ids)[0]
