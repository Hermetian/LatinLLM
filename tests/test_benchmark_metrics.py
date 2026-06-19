"""
Tests for scripts/benchmark.py.

Covers the WER/CER metric wrappers (the empty-string edge cases they add on top
of jiwer, which are easy to get wrong and matter when a model emits nothing) and
``evaluate_model``, the core benchmark loop. ``evaluate_model`` takes a pluggable
``transcribe_fn``, so it can be driven by a fake transcriber and needs no model,
audio files, or network — only the pure metric/normalization helpers it composes.
"""

import pytest

from benchmark import compute_wer, compute_cer, evaluate_model, BenchmarkResult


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


class TestEvaluateModel:
    """The core benchmark loop: aggregate WER/CER across a test set, in both
    orthographies, using a pluggable transcribe_fn. Driven here by fakes."""

    @staticmethod
    def _data(n, sentence="arma virumque canō"):
        # Only the keys evaluate_model reads ("audio", "sentence") are needed.
        return [{"audio": f"clip_{i}.wav", "sentence": sentence} for i in range(n)]

    def test_returns_benchmark_result_with_sample_count(self):
        result = evaluate_model(self._data(3), lambda audio: "arma", "m")
        assert isinstance(result, BenchmarkResult)
        assert result.model_name == "m"
        assert result.num_samples == 3

    def test_perfect_transcription_scores_zero(self):
        result = evaluate_model(
            self._data(3), lambda audio: "arma virumque canō", "perfect"
        )
        assert result.wer_classical == 0.0
        assert result.wer_common == 0.0
        assert result.cer_classical == 0.0
        assert result.cer_common == 0.0

    def test_empty_prediction_scores_one(self):
        result = evaluate_model(self._data(2), lambda audio: "", "silent")
        assert result.wer_classical == 1.0
        assert result.cer_classical == 1.0

    def test_transcribe_errors_are_caught_per_sample(self):
        def boom(audio):
            raise RuntimeError("model exploded")

        # An exception on a sample must not abort the run; it counts as no output.
        result = evaluate_model(self._data(2), boom, "broken")
        assert result.num_samples == 2
        assert result.wer_classical == 1.0

    def test_common_metric_ignores_macron_only_errors(self):
        # Prediction drops the macron: wrong in classical, identical in common.
        data = self._data(1, sentence="canō")
        result = evaluate_model(data, lambda audio: "cano", "macronless")
        assert result.cer_common == 0.0
        assert result.cer_classical > 0.0

    def test_sample_predictions_capped_at_ten(self):
        result = evaluate_model(self._data(15), lambda audio: "arma", "many")
        assert len(result.sample_predictions) == 10
        # Stored values are the normalized classical reference/hypothesis.
        assert result.sample_predictions[0]["prediction"] == "arma"
        assert result.sample_predictions[0]["reference"] == "arma virumque canō"

    def test_empty_test_set_yields_zero_not_nan(self):
        # np.mean([]) is nan, which serializes to invalid JSON; guard it.
        result = evaluate_model([], lambda audio: "x", "empty")
        assert result.num_samples == 0
        assert result.sample_predictions == []
        for value in (
            result.wer_classical,
            result.wer_common,
            result.cer_classical,
            result.cer_common,
        ):
            assert value == 0.0
