"""WER/CER computation for Whisper predictions."""

from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np

IGNORE_INDEX = -100


def restore_padding(label_ids: np.ndarray, pad_token_id: int) -> np.ndarray:
    """Replace ``IGNORE_INDEX`` placeholders with the tokenizer pad token."""
    restored = np.asarray(label_ids).copy()
    restored[restored == IGNORE_INDEX] = pad_token_id
    return restored


def normalize_texts(texts: Iterable[str]) -> List[str]:
    """Strip surrounding whitespace from decoded texts."""
    return [text.strip() for text in texts]


def compute_error_rates(
    predictions: Sequence[str], references: Sequence[str], digits: int = 4
) -> dict:
    """Compute word and character error rates for decoded transcripts."""
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions ({len(predictions)}) and references ({len(references)}) "
            "must have the same length"
        )
    if not predictions:
        raise ValueError("cannot compute error rates for an empty batch")

    import jiwer

    predictions = normalize_texts(predictions)
    references = normalize_texts(references)
    return {
        "wer": round(jiwer.wer(list(references), list(predictions)), digits),
        "cer": round(jiwer.cer(list(references), list(predictions)), digits),
    }
