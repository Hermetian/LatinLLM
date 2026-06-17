"""
Tests for scripts/prepare_dataset.py data-wrangling helpers.

These run without any network access or models. The prepare_samples tests build
tiny in-memory "datasets" (decoded audio arrays, no downloads) and write to a
pytest tmp_path, so they stay hermetic.
"""

import numpy as np
import pytest
import soundfile as sf

from prepare_dataset import split_data, deduplicate_samples, prepare_samples


def _make_samples(n):
    """Build n samples with stable, unique ids for tracking across a shuffle."""
    return [{"id": i, "sentence": f"sentence {i}", "duration": 1.0} for i in range(n)]


class TestSplitData:
    """Tests for the train/val/test splitter."""

    def test_default_ratios(self):
        train, val, test = split_data(_make_samples(100))
        assert len(train) == 80
        assert len(val) == 10
        assert len(test) == 10

    def test_partitions_are_complete_and_disjoint(self):
        samples = _make_samples(50)
        train, val, test = split_data(samples)
        ids = [s["id"] for s in train + val + test]
        # Every original sample appears exactly once across the three splits.
        assert sorted(ids) == list(range(50))

    def test_deterministic_for_same_seed(self):
        a = split_data(_make_samples(40), seed=7)
        b = split_data(_make_samples(40), seed=7)
        for split_a, split_b in zip(a, b):
            assert [s["id"] for s in split_a] == [s["id"] for s in split_b]

    def test_different_seed_changes_order(self):
        a_train = split_data(_make_samples(40), seed=1)[0]
        b_train = split_data(_make_samples(40), seed=2)[0]
        assert [s["id"] for s in a_train] != [s["id"] for s in b_train]

    def test_does_not_mutate_input(self):
        samples = _make_samples(30)
        original_order = [s["id"] for s in samples]
        split_data(samples)
        assert [s["id"] for s in samples] == original_order

    def test_custom_ratios(self):
        train, val, test = split_data(_make_samples(100), train_ratio=0.6, val_ratio=0.2)
        assert len(train) == 60
        assert len(val) == 20
        assert len(test) == 20


class TestDeduplicateSamples:
    """Tests for normalized-text deduplication."""

    def test_removes_exact_duplicates(self):
        samples = [
            {"sentence": "arma virumque"},
            {"sentence": "arma virumque"},
            {"sentence": "cano troiae"},
        ]
        unique = deduplicate_samples(samples)
        assert len(unique) == 2

    def test_is_case_and_whitespace_insensitive(self):
        samples = [
            {"sentence": "Arma Virumque"},
            {"sentence": "  arma virumque  "},
        ]
        unique = deduplicate_samples(samples)
        assert len(unique) == 1

    def test_keeps_first_occurrence(self):
        samples = [
            {"sentence": "first", "tag": "a"},
            {"sentence": "first", "tag": "b"},
        ]
        unique = deduplicate_samples(samples)
        assert unique[0]["tag"] == "a"

    def test_preserves_order_of_unique_items(self):
        samples = [
            {"sentence": "alpha"},
            {"sentence": "beta"},
            {"sentence": "alpha"},
            {"sentence": "gamma"},
        ]
        unique = deduplicate_samples(samples)
        assert [s["sentence"] for s in unique] == ["alpha", "beta", "gamma"]


def _audio_item(array, sampling_rate, transcription):
    """Build one in-memory dataset item shaped like the HF dataset rows."""
    return {
        "audio": {"array": array, "sampling_rate": sampling_rate},
        "transcription": transcription,
    }


class TestPrepareSamples:
    """End-to-end checks for prepare_samples (filtering + canonical audio out).

    These pin the fix for the channel-axis resampling bug: stereo / non-16kHz
    source clips must be written back as clean mono 16 kHz files.
    """

    def test_stereo_8k_written_as_mono_16k(self, tmp_path):
        sr = 8000
        frames = sr  # exactly 1.0 second
        left = np.zeros(frames, dtype=np.float32)
        right = np.full(frames, 0.4, dtype=np.float32)
        stereo = np.stack([left, right], axis=1)  # (8000, 2)

        out = prepare_samples(
            [_audio_item(stereo, sr, "Arma virumque canō")],
            tmp_path,
            orthography="classical",
            min_duration=0.5,
            max_duration=30.0,
        )

        assert len(out) == 1
        sample = out[0]
        # Transcript normalized: lowercased, macron preserved for classical.
        assert sample["sentence"] == "arma virumque canō"
        # Duration reflects the *source* clip, not the resampled frame count.
        assert sample["duration"] == pytest.approx(1.0)

        # The written file is canonical mono 16 kHz.
        data, file_sr = sf.read(sample["audio"], dtype="float32")
        assert file_sr == 16000
        assert data.ndim == 1
        assert abs(len(data) / frames - 2.0) < 0.05
        # Averaged channels (0.0 and 0.4) -> ~0.2 away from resampler edges.
        np.testing.assert_allclose(data[200:-200], 0.2, atol=1e-2)

    def test_common_orthography_strips_macrons(self, tmp_path):
        sr = 16000
        signal = np.zeros(sr, dtype=np.float32)
        out = prepare_samples(
            [_audio_item(signal, sr, "canō")],
            tmp_path,
            orthography="common",
            min_duration=0.5,
        )
        assert out[0]["sentence"] == "cano"
        assert out[0]["orthography"] == "common"

    def test_filters_too_short_and_too_long(self, tmp_path):
        sr = 16000
        short = _audio_item(np.zeros(int(0.2 * sr), dtype=np.float32), sr, "cano")
        long = _audio_item(np.zeros(int(40 * sr), dtype=np.float32), sr, "cano")
        out = prepare_samples(
            [short, long], tmp_path, min_duration=1.0, max_duration=30.0
        )
        assert out == []

    def test_skips_empty_transcription(self, tmp_path):
        sr = 16000
        signal = np.zeros(sr, dtype=np.float32)
        # Digits/punctuation only -> normalizes to empty -> dropped.
        out = prepare_samples(
            [_audio_item(signal, sr, "123 !!!")], tmp_path, min_duration=0.5
        )
        assert out == []
