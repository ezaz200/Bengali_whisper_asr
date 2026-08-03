"""Dataset assembly: pairing SLR37 transcripts with audio files and splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

SAMPLE_RATE = 16000


def build_audio_index(root: str | Path, pattern: str = "*.wav") -> Dict[str, str]:
    """Map audio file name (with extension) to its absolute path."""
    return {path.name: str(path) for path in Path(root).rglob(pattern)}


def pair_audio_with_transcripts(
    frame: pd.DataFrame,
    audio_index: Dict[str, str],
    utt_column: str = "utt_id",
    transcript_column: str = "transcription",
) -> pd.DataFrame:
    """Attach audio paths to transcripts, dropping unusable rows.

    Rows are dropped when no audio file matches the utterance id or when the
    transcription is missing/blank. The returned frame has a reset index and an
    added ``audio_path`` column.
    """
    for column in (utt_column, transcript_column):
        if column not in frame.columns:
            raise KeyError(f"missing required column: {column}")

    paired = frame.copy()
    paired["audio_path"] = paired[utt_column].map(audio_index)
    paired = paired.dropna(subset=["audio_path", transcript_column])
    paired = paired[paired[transcript_column].astype(str).str.strip().str.len() > 0]
    return paired.reset_index(drop=True)


def split_dataframe(
    frame: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train/validation/test frames.

    ``test_size`` is held out and then halved into validation and test.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1 (exclusive)")

    train, holdout = train_test_split(
        frame, test_size=test_size, random_state=random_state
    )
    validation, test = train_test_split(
        holdout, test_size=0.50, random_state=random_state
    )
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def read_transcript_tsv(path: str | Path, columns: Iterable[str] = ("utt_id", "transcription")) -> pd.DataFrame:
    """Read a headerless SLR37 style TSV into a named DataFrame."""
    frame = pd.read_csv(path, sep="\t", header=None)
    names = list(columns)
    if frame.shape[1] < len(names):
        raise ValueError(
            f"expected at least {len(names)} columns in {path}, got {frame.shape[1]}"
        )
    frame = frame.iloc[:, : len(names)]
    frame.columns = names
    return frame
