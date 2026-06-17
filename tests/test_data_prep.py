"""
Tests for scripts/prepare_dataset.py pure data-wrangling helpers.

These run without any network access, audio files, or models.
"""

from prepare_dataset import split_data, deduplicate_samples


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
