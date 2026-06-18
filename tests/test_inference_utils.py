"""
Tests for scripts/inference_utils.py.

Covers device selection (cuda -> mps -> cpu preference, plus the MPS CPU-fallback
guard) and the pure greedy CTC decoder that turns per-frame token IDs into text.
The decoder is the core of how a trained model's output becomes a transcript, so
its collapse/blank/word-boundary rules are pinned here.
"""

import os

import pytest
import torch

from inference_utils import get_device, ctc_greedy_decode


@pytest.fixture(autouse=True)
def _isolate_mps_fallback_env():
    """``get_device`` mutates ``os.environ`` (via ``setdefault``) when it selects
    MPS. Snapshot and restore that var around every test so it cannot leak
    between tests and cause order-dependent flakiness."""
    key = "PYTORCH_ENABLE_MPS_FALLBACK"
    had = key in os.environ
    prev = os.environ.get(key)
    os.environ.pop(key, None)
    yield
    os.environ.pop(key, None)
    if had:
        os.environ[key] = prev


class TestGetDevice:
    """Device preference order matches the training script: cuda > mps > cpu."""

    def test_prefers_cuda(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert get_device() == "cuda"

    def test_falls_back_to_mps(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert get_device() == "mps"
        # Selecting MPS must enable the CPU fallback so an op missing on MPS
        # transparently runs on CPU instead of crashing inference.
        assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"

    def test_falls_back_to_cpu(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        assert get_device() == "cpu"

    def test_does_not_set_fallback_for_cpu(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        get_device()
        assert "PYTORCH_ENABLE_MPS_FALLBACK" not in os.environ


class TestCtcGreedyDecode:
    """Greedy (best-path) CTC decode: collapse repeats, drop blank, '|' -> space."""

    @pytest.fixture
    def id_to_char(self):
        # 0 == blank/pad, 4 == word delimiter, the rest are characters.
        return {0: "<pad>", 4: "|", 5: "a", 6: "b", 7: "c"}

    def test_collapses_repeated_tokens(self, id_to_char):
        assert ctc_greedy_decode([5, 5, 5], id_to_char) == "a"

    def test_drops_blank_tokens(self, id_to_char):
        assert ctc_greedy_decode([0, 5, 0, 0, 6, 0], id_to_char) == "ab"

    def test_blank_separates_repeats(self, id_to_char):
        # Without the blank the two 'a's collapse; the blank keeps them apart.
        assert ctc_greedy_decode([5, 5], id_to_char) == "a"
        assert ctc_greedy_decode([5, 0, 5], id_to_char) == "aa"

    def test_delimiter_becomes_space(self, id_to_char):
        assert ctc_greedy_decode([5, 4, 6], id_to_char) == "a b"

    def test_full_word_sequence(self, id_to_char):
        # "ab cb" with repeats/blanks interspersed like real CTC output.
        ids = [5, 5, 6, 0, 4, 7, 6, 6]
        assert ctc_greedy_decode(ids, id_to_char) == "ab cb"

    def test_unknown_id_renders_question_mark(self, id_to_char):
        assert ctc_greedy_decode([99], id_to_char) == "?"

    def test_empty_sequence(self, id_to_char):
        assert ctc_greedy_decode([], id_to_char) == ""

    def test_all_blanks_decode_to_empty(self, id_to_char):
        assert ctc_greedy_decode([0, 0, 0], id_to_char) == ""

    def test_custom_blank_and_delimiter(self):
        id_to_char = {0: "x", 1: "<blank>", 2: "<sep>"}
        out = ctc_greedy_decode(
            [0, 0, 1, 2, 0], id_to_char, blank_id=1, word_delimiter="<sep>"
        )
        assert out == "x x"
