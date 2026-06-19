"""
Tests for scripts/inference_utils.py.

Covers device selection (cuda -> mps -> cpu preference, plus the MPS CPU-fallback
guard) and the pure greedy CTC decoder that turns per-frame token IDs into text.
The decoder is the core of how a trained model's output becomes a transcript, so
its collapse/blank/word-boundary rules are pinned here.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from inference_utils import get_device, ctc_greedy_decode, transcribe_waveform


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


class _FakeInputs(dict):
    """Stand-in for a BatchFeature: a dict that records the device it was moved
    to and supports ``**inputs`` unpacking into the model call."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.moved_to = None

    def to(self, device):
        self.moved_to = device
        return self


class _FakeProcessor:
    """Minimal processor capturing how transcribe_waveform feeds it audio and
    decodes ids. ``decode`` here is a plain id->char map (no CTC collapse) so the
    test pins the argmax/row-selection wiring, not processor.decode's internals
    (those are covered by ctc_greedy_decode)."""

    def __init__(self, id_to_char):
        self._id_to_char = id_to_char
        self.seen_sampling_rate = None
        self.last_inputs = None

    def __call__(self, waveform, sampling_rate, return_tensors):
        self.seen_sampling_rate = sampling_rate
        self.return_tensors = return_tensors
        self.last_inputs = _FakeInputs(input_values=torch.as_tensor(waveform).float())
        return self.last_inputs

    def decode(self, ids):
        return "".join(self._id_to_char.get(int(i), "?") for i in ids)


class _FakeModel:
    """Returns fixed logits and records the kwargs it was forwarded."""

    def __init__(self, logits):
        self._logits = logits
        self.seen_kwargs = None

    def __call__(self, **kwargs):
        self.seen_kwargs = kwargs
        return SimpleNamespace(logits=self._logits)


class TestTranscribeWaveform:
    """The shared inference body: feature-extract -> forward -> per-frame argmax
    -> processor.decode. Driven by fakes so no real model/audio is needed."""

    @staticmethod
    def _logits():
        # (batch=1, time=3, vocab=3); per-frame argmax -> [2, 0, 1].
        return torch.tensor(
            [[[0.1, 0.2, 0.9], [0.9, 0.1, 0.0], [0.0, 0.8, 0.1]]]
        )

    def test_argmaxes_and_decodes_to_text(self):
        proc = _FakeProcessor({0: "a", 1: "b", 2: "c"})
        model = _FakeModel(self._logits())
        out = transcribe_waveform(model, proc, "cpu", np.zeros(8, dtype=np.float32))
        # argmax per frame [2, 0, 1] -> "c", "a", "b".
        assert out == "cab"

    def test_moves_inputs_to_device(self):
        proc = _FakeProcessor({0: "a", 1: "b", 2: "c"})
        model = _FakeModel(self._logits())
        transcribe_waveform(model, proc, "meta", np.zeros(8, dtype=np.float32))
        assert proc.last_inputs.moved_to == "meta"

    def test_forwards_processor_output_to_model(self):
        proc = _FakeProcessor({0: "a", 1: "b", 2: "c"})
        model = _FakeModel(self._logits())
        transcribe_waveform(model, proc, "cpu", np.zeros(8, dtype=np.float32))
        # The model is called with exactly the (device-moved) processor inputs.
        assert "input_values" in model.seen_kwargs

    def test_defaults_to_16k_sampling_rate(self):
        proc = _FakeProcessor({0: "a"})
        model = _FakeModel(self._logits())
        transcribe_waveform(model, proc, "cpu", np.zeros(8, dtype=np.float32))
        assert proc.seen_sampling_rate == 16000

    def test_sampling_rate_is_passed_through(self):
        proc = _FakeProcessor({0: "a"})
        model = _FakeModel(self._logits())
        transcribe_waveform(
            model, proc, "cpu", np.zeros(8, dtype=np.float32), sampling_rate=8000
        )
        assert proc.seen_sampling_rate == 8000
