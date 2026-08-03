import pytest

torch = pytest.importorskip("torch")

from bengali_asr.collate import (  # noqa: E402
    IGNORE_INDEX,
    SpeechCollator,
    pad_label_batch,
    stack_input_features,
)


class _Tokenizer:
    def __init__(self, pad_token_id=0):
        self.pad_token_id = pad_token_id


class _Processor:
    def __init__(self, pad_token_id=0):
        self.tokenizer = _Tokenizer(pad_token_id)


def test_stack_input_features_builds_batch_dimension():
    features = [torch.zeros(80, 3000), torch.ones(80, 3000)]

    assert stack_input_features(features).shape == (2, 80, 3000)


def test_stack_input_features_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="mismatched shapes"):
        stack_input_features([torch.zeros(80, 3000), torch.zeros(80, 10)])


def test_stack_input_features_rejects_empty_batch():
    with pytest.raises(ValueError, match="empty batch"):
        stack_input_features([])


def test_pad_label_batch_pads_with_ignore_index():
    labels = [torch.tensor([5, 6, 7]), torch.tensor([8])]

    padded = pad_label_batch(labels)

    assert padded.shape == (2, 3)
    assert padded.tolist() == [[5, 6, 7], [8, IGNORE_INDEX, IGNORE_INDEX]]


def test_pad_label_batch_keeps_eos_tokens_inside_sequences():
    # 0 is Whisper's pad token and also its EOS token; real occurrences must
    # stay in the loss.
    labels = [torch.tensor([5, 0]), torch.tensor([6, 7, 0])]

    padded = pad_label_batch(labels)

    assert padded.tolist() == [[5, 0, IGNORE_INDEX], [6, 7, 0]]


def test_pad_label_batch_keeps_equal_length_labels_intact():
    labels = [torch.tensor([1, 2]), torch.tensor([3, 4])]

    assert pad_label_batch(labels).tolist() == [[1, 2], [3, 4]]


def test_pad_label_batch_rejects_empty_batch():
    with pytest.raises(ValueError, match="empty batch"):
        pad_label_batch([])


def test_speech_collator_returns_features_and_padded_labels():
    collator = SpeechCollator(processor=_Processor(pad_token_id=0))
    batch = collator(
        [
            {"input_features": torch.zeros(80, 3000), "labels": torch.tensor([5, 0])},
            {"input_features": torch.ones(80, 3000), "labels": torch.tensor([6])},
        ]
    )

    assert batch["input_features"].shape == (2, 80, 3000)
    assert batch["labels"].tolist() == [
        [5, 0],
        [6, IGNORE_INDEX],
    ]
