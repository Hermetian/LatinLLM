"""
Tests for the WER/CER metric wrappers in scripts/benchmark.py.

These focus on the empty-string edge cases the wrappers add on top of jiwer,
which are easy to get wrong and matter when a model emits nothing.
"""

import pytest

from benchmark import compute_wer, compute_cer


class TestComputeWER:
    def test_identical(self):
        assert compute_wer("arma virumque cano", "arma virumque cano") == 0.0

    def test_single_substitution(self):
        # Two reference words, one wrong -> 50% WER.
        assert compute_wer("arma cano", "arma canit") == pytest.approx(0.5)

    def test_empty_reference_and_hypothesis(self):
        assert compute_wer("", "") == 0.0

    def test_empty_reference_nonempty_hypothesis(self):
        assert compute_wer("", "arma") == 1.0

    def test_nonempty_reference_empty_hypothesis(self):
        assert compute_wer("arma virumque", "") == 1.0

    def test_whitespace_only_treated_as_empty(self):
        assert compute_wer("   ", "   ") == 0.0


class TestComputeCER:
    def test_identical(self):
        assert compute_cer("cano", "cano") == 0.0

    def test_single_char_error(self):
        # One of four characters wrong -> 25% CER.
        assert compute_cer("cano", "canu") == pytest.approx(0.25)

    def test_empty_reference_and_hypothesis(self):
        assert compute_cer("", "") == 0.0

    def test_empty_reference_nonempty_hypothesis(self):
        assert compute_cer("", "x") == 1.0

    def test_nonempty_reference_empty_hypothesis(self):
        assert compute_cer("cano", "") == 1.0
