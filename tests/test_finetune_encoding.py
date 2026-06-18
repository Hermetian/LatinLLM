"""
Tests for the label-encoding and vocabulary helpers in scripts/finetune_mms.py.

`encode_transcript` is the most fragile part of the training pipeline: labels
must be encoded with the small Latin CTC vocab (38 classes for classical, NOT
the 183-class Italian processor tokenizer), and spaces must become the
word-delimiter pipe `|` rather than a literal space token. Getting either wrong
produces out-of-range label IDs or broken word boundaries that silently wreck
CTC training. These tests pin that contract so it cannot regress.

Importing finetune_mms pulls in torch/transformers but performs no network or
model downloads, so the suite stays hermetic.
"""

import json

import pytest

from finetune_mms import (
    encode_transcript,
    encode_and_pad_labels,
    create_latin_vocabulary,
)


@pytest.fixture
def vocab():
    """A minimal Latin-style CTC vocab with the standard special tokens."""
    base = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4}
    for ch in "abcdefghijklmnopqrstuvwxyzāēīōūȳ":
        base[ch] = len(base)
    return base


class TestEncodeTranscript:
    def test_spaces_become_pipe(self, vocab):
        assert encode_transcript("a b", vocab) == [vocab["a"], vocab["|"], vocab["b"]]

    def test_never_emits_a_literal_space(self, vocab):
        """No space character should be looked up; the pipe stands in for it."""
        ids = encode_transcript("arma virumque cano", vocab)
        assert ids.count(vocab["|"]) == 2  # two word boundaries
        assert vocab.get(" ") is None  # space isn't even in the vocab...
        assert vocab["<unk>"] not in ids  # ...and must not leak through as <unk>

    def test_is_case_insensitive(self, vocab):
        assert encode_transcript("ARMA", vocab) == encode_transcript("arma", vocab)

    def test_macrons_map_to_their_own_tokens(self, vocab):
        ids = encode_transcript("canō", vocab)
        assert ids == [vocab["c"], vocab["a"], vocab["n"], vocab["ō"]]
        assert vocab["<unk>"] not in ids

    def test_unknown_chars_fall_back_to_unk(self, vocab):
        # 'ß' is not in the Latin vocab -> <unk>; 'a' is known.
        assert encode_transcript("aß", vocab) == [vocab["a"], vocab["<unk>"]]

    def test_all_ids_are_within_vocab_range(self, vocab):
        ids = encode_transcript("arma virumque canō trōiae quī prīmus", vocab)
        assert ids, "expected a non-empty encoding"
        assert all(0 <= i < len(vocab) for i in ids)

    def test_empty_string_yields_empty_list(self, vocab):
        assert encode_transcript("", vocab) == []

    def test_falls_back_to_default_special_ids(self):
        """With special tokens absent, <unk>/| default to 3/4 (CTC convention)."""
        sparse = {"a": 10}
        # ' ' -> default delimiter 4; 'z' (unknown) -> default unk 3.
        assert encode_transcript("a z", sparse) == [10, 4, 3]


class TestEncodeAndPadLabels:
    def test_rows_are_padded_to_common_length(self, vocab):
        rows = encode_and_pad_labels(["a", "abc"], vocab)
        assert len(rows) == 2
        assert all(len(r) == 3 for r in rows)  # padded to len("abc")

    def test_pads_with_pad_id(self, vocab):
        rows = encode_and_pad_labels(["a", "ab"], vocab)
        pad_id = vocab["<pad>"]
        # First row ("a") gets one trailing pad to match "ab".
        assert rows[0] == [vocab["a"], pad_id]
        assert rows[1] == [vocab["a"], vocab["b"]]

    def test_custom_pad_id_is_used(self, vocab):
        rows = encode_and_pad_labels(["a", "ab"], vocab, pad_id=99)
        assert rows[0] == [vocab["a"], 99]

    def test_matches_encode_transcript_for_the_content(self, vocab):
        rows = encode_and_pad_labels(["a b"], vocab)
        assert rows[0] == encode_transcript("a b", vocab)  # single row: no padding

    def test_empty_batch_rows(self, vocab):
        # Both empty -> max_len 0 -> two empty rows (no crash on max()).
        assert encode_and_pad_labels(["", ""], vocab) == [[], []]

    def test_raises_on_out_of_range_label(self):
        """A malformed/tiny vocab where space -> '|' (default id 4) exceeds the
        vocab size must fail fast rather than silently break CTC loss later."""
        tiny = {"a": 0}  # len 1; encode_transcript emits 4 for the space
        with pytest.raises(ValueError):
            encode_and_pad_labels(["a a"], tiny)


class TestCreateLatinVocabulary:
    def test_loads_nested_vocabulary_format(self, tmp_path):
        vocab_file = tmp_path / "vocab.json"
        vocab_file.write_text(
            json.dumps({"vocabulary": {"<pad>": 0, "a": 1}, "orthography": "classical"}),
            encoding="utf-8",
        )
        assert create_latin_vocabulary(str(vocab_file)) == {"<pad>": 0, "a": 1}

    def test_loads_flat_vocabulary_format(self, tmp_path):
        vocab_file = tmp_path / "vocab.json"
        flat = {"<pad>": 0, "a": 1, "b": 2}
        vocab_file.write_text(json.dumps(flat), encoding="utf-8")
        assert create_latin_vocabulary(str(vocab_file)) == flat

    def test_default_vocab_when_file_missing(self, tmp_path):
        out = create_latin_vocabulary(str(tmp_path / "does_not_exist.json"))
        # Canonical special-token indices and classical (macron) coverage.
        assert out["<pad>"] == 0
        assert out["<unk>"] == 3
        assert out["|"] == 4
        assert "ā" in out and "ō" in out

    def test_default_vocab_has_no_space_token(self, tmp_path):
        """The no-file fallback must match build_ctc_vocabulary: 38 classical
        tokens and NO literal space (word boundaries are the '|' delimiter)."""
        out = create_latin_vocabulary(str(tmp_path / "does_not_exist.json"))
        assert " " not in out
        assert len(out) == 38

    def test_default_vocab_round_trips_through_encode(self, tmp_path):
        """The default vocab must encode Latin text with no out-of-range IDs."""
        vocab = create_latin_vocabulary(str(tmp_path / "missing.json"))
        ids = encode_transcript("arma virumque canō", vocab)
        assert all(0 <= i < len(vocab) for i in ids)
        assert vocab["|"] in ids  # space encoded as the delimiter
