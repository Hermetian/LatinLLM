"""
Tests for scripts/transcribe.py — the user-facing transcription CLI.

The actual model forward pass is exercised by test_inference_utils.py
(``transcribe_waveform``); here we pin ``transcribe_files``' fail-fast
validation, which runs *before* the slow model load and therefore needs no model
or audio decoding. Importing the module must also stay hermetic: it does no model
download or load at import time.
"""

import pytest

from transcribe import transcribe_files, DEFAULT_MODEL


class TestTranscribeFilesValidation:
    """The CLI validates the model dir and every audio path up front, raising a
    legible FileNotFoundError instead of an opaque transformers error later."""

    def test_missing_model_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError) as exc:
            transcribe_files(["clip.wav"], str(tmp_path / "no_such_model"))
        assert "Model not found" in str(exc.value)

    def test_missing_audio_raises_before_model_load(self, tmp_path):
        # An existing (empty) dir passes the model-exists check; the missing audio
        # must then raise *before* any from_pretrained call, so this stays
        # hermetic (no model is ever loaded).
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        with pytest.raises(FileNotFoundError) as exc:
            transcribe_files([str(tmp_path / "missing.wav")], str(model_dir))
        assert "Audio file(s) not found" in str(exc.value)

    def test_missing_audio_message_lists_the_bad_path(self, tmp_path):
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        bad = str(tmp_path / "ghost.wav")
        with pytest.raises(FileNotFoundError) as exc:
            transcribe_files([bad], str(model_dir))
        assert bad in str(exc.value)


def test_default_model_lives_under_models_dir():
    """The default model path points inside the project's models/ directory."""
    assert DEFAULT_MODEL.parent.name == "models"
