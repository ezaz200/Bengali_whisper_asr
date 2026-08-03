"""Reusable pieces of the Bengali Whisper ASR fine-tuning pipeline.

``bengali_asr.collate`` is not imported here because it requires torch; import
it explicitly when needed.
"""

from bengali_asr.audio import (
    add_gaussian_noise,
    augment,
    cap_duration,
    preprocess_audio,
    time_stretch,
)
from bengali_asr.data import (
    build_audio_index,
    pair_audio_with_transcripts,
    read_transcript_tsv,
    split_dataframe,
)
from bengali_asr.metrics import compute_error_rates, normalize_texts, restore_padding

__all__ = [
    "add_gaussian_noise",
    "augment",
    "build_audio_index",
    "cap_duration",
    "compute_error_rates",
    "normalize_texts",
    "pair_audio_with_transcripts",
    "preprocess_audio",
    "read_transcript_tsv",
    "restore_padding",
    "split_dataframe",
    "time_stretch",
]
