"""Batch collation for Whisper sequence-to-sequence training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import torch

IGNORE_INDEX = -100


def stack_input_features(features: Sequence[torch.Tensor]) -> torch.Tensor:
    """Stack equally shaped log-Mel features into a batch tensor."""
    if not features:
        raise ValueError("cannot stack an empty batch")
    shapes = {tuple(feature.shape) for feature in features}
    if len(shapes) > 1:
        raise ValueError(f"input features have mismatched shapes: {sorted(shapes)}")
    return torch.stack(list(features))


def pad_label_batch(
    labels: Sequence[torch.Tensor], pad_token_id: int | None = None
) -> torch.Tensor:
    """Right-pad label sequences with ``IGNORE_INDEX``.

    Existing ``pad_token_id`` positions are also replaced by ``IGNORE_INDEX`` so
    the loss ignores them.
    """
    if not labels:
        raise ValueError("cannot pad an empty batch")
    max_length = max(label.shape[0] for label in labels)
    padded = torch.stack(
        [
            torch.cat(
                [
                    label,
                    torch.full(
                        (max_length - label.shape[0],), IGNORE_INDEX, dtype=torch.long
                    ),
                ]
            )
            for label in labels
        ]
    )
    if pad_token_id is not None:
        padded[padded == pad_token_id] = IGNORE_INDEX
    return padded


@dataclass
class SpeechCollator:
    """Collate dataset items into a Whisper training batch."""

    processor: Any

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        return {
            "input_features": stack_input_features(
                [feature["input_features"] for feature in features]
            ),
            "labels": pad_label_batch(
                [feature["labels"] for feature in features],
                pad_token_id=self.processor.tokenizer.pad_token_id,
            ),
        }
