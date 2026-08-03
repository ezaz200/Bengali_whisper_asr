import pandas as pd
import pytest

from bengali_asr.data import (
    build_audio_index,
    pair_audio_with_transcripts,
    read_transcript_tsv,
    split_dataframe,
)


def _write_wavs(root, names):
    wavs = root / "wavs"
    wavs.mkdir()
    for name in names:
        (wavs / name).write_bytes(b"")
    return wavs


def test_build_audio_index_maps_names_to_paths(tmp_path):
    _write_wavs(tmp_path, ["a.wav", "b.wav"])
    nested = tmp_path / "wavs" / "extra"
    nested.mkdir()
    (nested / "c.wav").write_bytes(b"")

    index = build_audio_index(tmp_path)

    assert set(index) == {"a.wav", "b.wav", "c.wav"}
    assert index["c.wav"].endswith("wavs/extra/c.wav")


def test_build_audio_index_respects_pattern_and_empty_root(tmp_path):
    _write_wavs(tmp_path, ["a.wav"])
    (tmp_path / "wavs" / "a.flac").write_bytes(b"")

    assert set(build_audio_index(tmp_path, pattern="*.flac")) == {"a.flac"}
    assert build_audio_index(tmp_path / "wavs" / "missing") == {}


def test_pair_audio_with_transcripts_drops_unusable_rows():
    frame = pd.DataFrame(
        {
            "utt_id": ["a.wav", "b.wav", "c.wav", "d.wav"],
            "transcription": ["ভাল", "   ", "মন্দ", None],
        }
    )
    index = {"a.wav": "/data/a.wav", "b.wav": "/data/b.wav", "d.wav": "/data/d.wav"}

    paired = pair_audio_with_transcripts(frame, index)

    assert list(paired["utt_id"]) == ["a.wav"]
    assert list(paired["audio_path"]) == ["/data/a.wav"]
    assert list(paired.index) == [0]


def test_pair_audio_with_transcripts_does_not_mutate_input():
    frame = pd.DataFrame({"utt_id": ["a.wav"], "transcription": ["ভাল"]})

    pair_audio_with_transcripts(frame, {"a.wav": "/data/a.wav"})

    assert "audio_path" not in frame.columns


def test_pair_audio_with_transcripts_requires_columns():
    frame = pd.DataFrame({"utt_id": ["a.wav"]})

    with pytest.raises(KeyError, match="transcription"):
        pair_audio_with_transcripts(frame, {})


def test_split_dataframe_partitions_all_rows_without_overlap():
    frame = pd.DataFrame({"utt_id": [f"{i}.wav" for i in range(100)]})

    train, validation, test = split_dataframe(frame)

    assert (len(train), len(validation), len(test)) == (80, 10, 10)
    ids = [set(part["utt_id"]) for part in (train, validation, test)]
    assert set.union(*ids) == set(frame["utt_id"])
    assert sum(len(part) for part in ids) == 100
    assert all(list(part.index) == list(range(len(part))) for part in (train, validation, test))


def test_split_dataframe_is_deterministic_for_a_seed():
    frame = pd.DataFrame({"utt_id": [f"{i}.wav" for i in range(50)]})

    first = split_dataframe(frame, random_state=7)
    second = split_dataframe(frame, random_state=7)
    other = split_dataframe(frame, random_state=8)

    assert list(first[0]["utt_id"]) == list(second[0]["utt_id"])
    assert list(first[0]["utt_id"]) != list(other[0]["utt_id"])


@pytest.mark.parametrize("test_size", [0.0, 1.0, -0.1, 2.0])
def test_split_dataframe_rejects_invalid_test_size(test_size):
    frame = pd.DataFrame({"utt_id": ["a.wav", "b.wav"]})

    with pytest.raises(ValueError, match="test_size"):
        split_dataframe(frame, test_size=test_size)


def test_read_transcript_tsv_names_columns(tmp_path):
    path = tmp_path / "utt.tsv"
    path.write_text("a.wav\tভাল\nb.wav\tমন্দ\n", encoding="utf-8")

    frame = read_transcript_tsv(path)

    assert list(frame.columns) == ["utt_id", "transcription"]
    assert list(frame["transcription"]) == ["ভাল", "মন্দ"]


def test_read_transcript_tsv_rejects_too_few_columns(tmp_path):
    path = tmp_path / "utt.tsv"
    path.write_text("a.wav\nb.wav\n", encoding="utf-8")

    with pytest.raises(ValueError, match="expected at least 2 columns"):
        read_transcript_tsv(path)
