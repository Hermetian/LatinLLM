"""
Tests for scripts/audio_utils.py.

Covers the mono-conversion and load/resample pipeline that feeds both training
and evaluation. These guard against the channel-axis-resampling class of bug
that the helper was introduced to fix.
"""

import tempfile
import os

import numpy as np
import pytest

from audio_utils import to_mono, resample_waveform, prepare_waveform, load_audio


class TestToMono:
    """Tests for the channel-collapsing helper."""

    def test_mono_passthrough(self):
        """1-D input should be returned unchanged (as float32)."""
        signal = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
        result = to_mono(signal)
        assert result.ndim == 1
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, signal)

    def test_stereo_is_averaged(self):
        """(frames, 2) input should average the two channels."""
        left = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        right = np.array([0.0, 2.0, -1.0], dtype=np.float32)
        stereo = np.stack([left, right], axis=1)  # shape (3, 2)
        result = to_mono(stereo)
        assert result.shape == (3,)
        np.testing.assert_allclose(result, [0.5, 1.5, 0.0])

    def test_multichannel_is_averaged(self):
        """More than two channels should also be averaged."""
        frame = np.array([[0.0, 3.0, 6.0]], dtype=np.float32)  # one frame, 3 ch
        result = to_mono(frame)
        assert result.shape == (1,)
        np.testing.assert_allclose(result, [3.0])

    def test_rejects_3d(self):
        """Unexpected dimensionality should raise rather than corrupt data."""
        with pytest.raises(ValueError):
            to_mono(np.zeros((2, 2, 2), dtype=np.float32))


class TestResampleWaveform:
    """Tests for the mono-only resampler."""

    def test_no_op_when_rates_match(self):
        """Equal rates return the same samples as a contiguous float32 copy."""
        signal = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
        result = resample_waveform(signal, 16000, 16000)
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, signal)

    def test_no_op_returns_independent_copy(self):
        """The no-op path must not alias the caller's array."""
        signal = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        result = resample_waveform(signal, 16000, 16000)
        result[0] = 9.0
        assert signal[0] == np.float32(0.1)  # caller's input untouched

    def test_upsample_doubles_length(self):
        """8k -> 16k roughly doubles the sample count and stays 1-D."""
        signal = np.sin(np.linspace(0, 6.28, 8000)).astype(np.float32) * 0.5
        result = resample_waveform(signal, 8000, 16000)
        assert result.ndim == 1
        assert result.dtype == np.float32
        assert abs(len(result) / len(signal) - 2.0) < 0.05

    def test_downsample_halves_length(self):
        """16k -> 8k roughly halves the sample count."""
        signal = np.sin(np.linspace(0, 6.28, 16000)).astype(np.float32) * 0.5
        result = resample_waveform(signal, 16000, 8000)
        assert abs(len(result) / len(signal) - 0.5) < 0.05


class TestPrepareWaveform:
    """Tests for the in-memory mono -> resample pipeline (load_audio's core)."""

    def test_mono_16k_passthrough(self):
        """Mono at the target rate is returned unchanged (as float32)."""
        signal = np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float32)
        result = prepare_waveform(signal, 16000, 16000)
        assert result.ndim == 1
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, signal)

    def test_stereo_non16k_is_collapsed_then_resampled(self):
        """The exact bug class this helper fixes: stereo AND needs resampling.

        The old inline path resampled a ``(1, frames, channels)`` tensor along
        the channel axis, corrupting the clip. Here the channels must be
        averaged first, then the time axis resampled.
        """
        src_sr, target_sr = 8000, 16000
        left = np.zeros(src_sr, dtype=np.float32)
        right = np.full(src_sr, 0.4, dtype=np.float32)
        stereo = np.stack([left, right], axis=1)  # (8000, 2)

        result = prepare_waveform(stereo, src_sr, target_sr)

        assert result.ndim == 1  # collapsed to mono
        assert result.dtype == np.float32
        assert abs(len(result) / src_sr - 2.0) < 0.05  # ~16000 samples
        # Channel average is 0.2 everywhere; ignore resampler ringing at edges.
        np.testing.assert_allclose(result[200:-200], 0.2, atol=1e-2)


def _write_wav(samples: np.ndarray, sample_rate: int) -> str:
    """Write a temp wav file and return its path (caller deletes)."""
    import soundfile as sf

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    try:
        sf.write(tmp.name, samples, sample_rate)
    except Exception:
        os.unlink(tmp.name)
        raise
    return tmp.name


class TestLoadAudio:
    """Tests for the full load + resample pipeline."""

    def test_mono_16k_roundtrip(self):
        """A mono 16k clip should load back as a 1-D float32 array."""
        sr = 16000
        signal = np.sin(np.linspace(0, 6.28, sr)).astype(np.float32) * 0.5
        path = _write_wav(signal, sr)
        try:
            result = load_audio(path, target_sr=sr)
        finally:
            os.unlink(path)
        assert result.ndim == 1
        assert result.dtype == np.float32
        assert len(result) == sr
        np.testing.assert_allclose(result, signal, atol=1e-4)

    def test_stereo_collapsed_to_mono(self):
        """A stereo clip should be averaged to a single channel."""
        sr = 16000
        left = np.zeros(sr, dtype=np.float32)
        right = np.ones(sr, dtype=np.float32) * 0.4
        stereo = np.stack([left, right], axis=1)
        path = _write_wav(stereo, sr)
        try:
            result = load_audio(path, target_sr=sr)
        finally:
            os.unlink(path)
        assert result.ndim == 1
        assert len(result) == sr
        # Average of 0.0 and 0.4 channels.
        np.testing.assert_allclose(result, np.full(sr, 0.2, dtype=np.float32), atol=1e-4)

    def test_resampled_to_target_rate(self):
        """An 8k clip loaded at 16k should roughly double in length and stay 1-D."""
        src_sr, target_sr = 8000, 16000
        signal = np.sin(np.linspace(0, 6.28, src_sr)).astype(np.float32) * 0.5
        path = _write_wav(signal, src_sr)
        try:
            result = load_audio(path, target_sr=target_sr)
        finally:
            os.unlink(path)
        assert result.ndim == 1
        assert result.dtype == np.float32
        ratio = len(result) / len(signal)
        assert abs(ratio - 2.0) < 0.05
