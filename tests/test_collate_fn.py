"""
Tests for ``collate_fn`` in scripts/finetune_mms.py — the training data collator.

ARCHITECTURE.md flags ``collate_fn`` as the most fragile part of the training
pipeline: it bakes in several non-obvious Apple-MPS workarounds plus the CTC
label contract, and a "helpful" change to any of them silently breaks training
rather than failing loudly. These tests pin that contract so it can't regress:

- **No attention mask.** The collator calls the processor with
  ``return_attention_mask=False`` because boolean-indexing the mask crashes on
  MPS. The output must therefore contain *only* ``input_values`` and ``labels``.
- **float32 output.** fp16 is disabled on MPS, so the collated ``input_values``
  must be float32 even when the source audio array is float64.
- **Labels use the Latin vocab, padded with -100.** Spaces become the pipe
  ``|`` (never a literal space token), and pad positions are set to ``-100`` so
  CTC loss ignores them — NOT the literal ``<pad>`` id, which CTC would treat as
  the blank symbol.
- **NaN/Inf audio is scrubbed.** A corrupt clip is zeroed before the forward
  pass so it can't poison the loss.

The processor here is constructed locally (feature extractor + a tiny CTC
tokenizer over a temp vocab), mirroring ``setup_model_and_processor`` exactly but
without downloading the 1B MMS model — so the suite stays hermetic.
"""

import json

import numpy as np
import pytest
import torch

from finetune_mms import collate_fn, encode_transcript


@pytest.fixture
def vocab():
    """A minimal Latin CTC vocab with the standard special tokens (matches the
    fixture used by the encoding tests)."""
    base = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4}
    for ch in "abcdefghijklmnopqrstuvwxyzāēīōūȳ":
        base[ch] = len(base)
    return base


@pytest.fixture
def processor(vocab, tmp_path):
    """A real Wav2Vec2Processor built exactly as setup_model_and_processor does
    (feature_size=1, 16 kHz, do_normalize) but over the Latin vocab — no network
    or model download. collate_fn only ever uses the feature-extractor half; the
    tokenizer is present for faithfulness, not used for label encoding."""
    from transformers import (
        Wav2Vec2CTCTokenizer,
        Wav2Vec2FeatureExtractor,
        Wav2Vec2Processor,
    )

    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_path),
        unk_token="<unk>",
        pad_token="<pad>",
        word_delimiter_token="|",
    )
    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=16000,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=True,
    )
    return Wav2Vec2Processor(
        feature_extractor=feature_extractor, tokenizer=tokenizer
    )


def _batch(*pairs):
    """Build a collate_fn batch from (num_samples, text) pairs."""
    return [
        {"input_values": np.full(n, 0.1, dtype=np.float32), "text": text}
        for n, text in pairs
    ]


class TestCollateFn:
    def test_output_has_only_input_values_and_labels(self, processor, vocab):
        """MPS workaround: the attention mask is deliberately omitted (boolean
        indexing it crashes on MPS), so no other keys may sneak in."""
        out = collate_fn(_batch((16000, "arma"), (8000, "cano")), processor, vocab)
        assert set(out.keys()) == {"input_values", "labels"}
        assert "attention_mask" not in out

    def test_input_values_are_float32_for_any_source_dtype(self, processor, vocab):
        """The batch handed to the model must be float32 — fp16 is disabled on MPS
        and float64 would mismatch the model weights. HF audio arrays can arrive
        as float64, so feed float64 here and pin that the collated batch is still
        float32. (The feature extractor already yields float32, so this pins the
        output contract rather than the belt-and-suspenders ``.float()`` line.)"""
        out = collate_fn(
            [{"input_values": np.full(16000, 0.1, dtype=np.float64), "text": "arma"}],
            processor,
            vocab,
        )
        assert out["input_values"].dtype == torch.float32

    def test_audio_is_batched_and_padded_to_the_longest_clip(self, processor, vocab):
        out = collate_fn(_batch((16000, "arma"), (8000, "cano")), processor, vocab)
        # Two clips, padded out to the 16000-sample one.
        assert out["input_values"].shape == (2, 16000)

    def test_labels_are_long_dtype(self, processor, vocab):
        out = collate_fn(_batch((16000, "arma")), processor, vocab)
        assert out["labels"].dtype == torch.long

    def test_label_content_matches_encode_transcript(self, processor, vocab):
        """The non-pad portion of each row must equal encode_transcript, with the
        space encoded as the pipe delimiter — not a literal space token."""
        out = collate_fn(_batch((16000, "arma virumque")), processor, vocab)
        expected = encode_transcript("arma virumque", vocab)
        assert out["labels"][0].tolist() == expected
        assert vocab["|"] in expected  # the space became the delimiter

    def test_short_rows_are_padded_with_minus_100(self, processor, vocab):
        """Shorter transcripts are right-padded with -100 (CTC's ignore index),
        NOT the literal <pad> id, which CTC would treat as the blank symbol."""
        out = collate_fn(_batch((16000, "arma"), (16000, "arma virumque")), processor, vocab)
        short = out["labels"][0].tolist()
        encoded = encode_transcript("arma", vocab)
        assert short[: len(encoded)] == encoded
        assert set(short[len(encoded):]) == {-100}
        # The pad id (0) itself must never survive into the label tensor.
        assert vocab["<pad>"] not in short

    def test_masking_uses_the_vocab_pad_id_not_a_hardcoded_zero(self, processor):
        """Padding is masked to -100 by the vocab's *actual* ``<pad>`` id, not a
        hardcoded 0. Here ``<pad>`` is id 7 while a real character 'a' sits at id
        0: the 'a' label must survive and only the id-7 padding becomes -100. A
        regression that masked ``== 0`` would blank the 'a' and leak the real pad
        id into the CTC target. (collate_fn never uses the processor's tokenizer,
        so the standard `processor` fixture pairs fine with this odd vocab.)"""
        # Dense vocab so every id (including <pad>=7) stays < len(vocab).
        weird = {"a": 0, "b": 1, "c": 2, "<unk>": 3, "|": 4, "d": 5, "e": 6, "<pad>": 7}
        out = collate_fn(_batch((16000, "a"), (16000, "ab")), processor, weird)
        assert out["labels"][0].tolist() == [0, -100]  # 'a' kept; pad(7) -> -100
        assert out["labels"][1].tolist() == [0, 1]

    def test_preserves_audio_to_label_pairing(self, processor, vocab):
        """Row i of input_values and labels must both correspond to batch item i.
        Distinct audio lengths *and* distinct transcripts make a misorder
        detectable: a future "sort by length" optimization that resorted one
        tensor without the other would silently train on mismatched pairs."""
        out = collate_fn(_batch((16000, "arma"), (8000, "canō")), processor, vocab)
        arma = encode_transcript("arma", vocab)
        assert out["labels"][0].tolist()[: len(arma)] == arma
        assert out["labels"][1].tolist() == encode_transcript("canō", vocab)
        assert out["input_values"].shape == (2, 16000)  # padded to the longer clip

    def test_empty_transcript_row_is_all_ignored(self, processor, vocab):
        """An empty transcript in a batch encodes to an all -100 row (target
        length 0), never a row of literal pad ids."""
        out = collate_fn(_batch((4000, ""), (4000, "ab")), processor, vocab)
        assert out["labels"][0].tolist() == [-100, -100]
        assert out["labels"][1].tolist() == encode_transcript("ab", vocab)

    def test_nan_or_inf_audio_is_scrubbed(self, processor, vocab):
        """A corrupt clip (NaN/Inf samples) must be zeroed before the forward
        pass so it can't poison the loss — the output must be finite."""
        bad = np.full(16000, 0.1, dtype=np.float32)
        bad[10] = np.nan
        bad[20] = np.inf
        bad[30] = -np.inf
        out = collate_fn([{"input_values": bad, "text": "arma"}], processor, vocab)
        assert torch.isfinite(out["input_values"]).all()

    def test_raises_on_label_out_of_vocab_range(self, processor):
        """A too-small vocab (where the space->'|' default id 4 exceeds vocab
        size) must fail fast in encode_and_pad_labels rather than emit an
        out-of-range label that crashes CTC loss deep in the backward pass."""
        tiny = {"a": 0}
        with pytest.raises(ValueError):
            collate_fn(_batch((16000, "a a")), processor, tiny)
