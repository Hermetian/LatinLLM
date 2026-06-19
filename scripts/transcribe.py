#!/usr/bin/env python3
"""
LatinLLM Transcribe CLI

Transcribe one or more audio files with a fine-tuned Latin MMS model.

This is the simple, user-facing inference entry point. The other scripts each
need a specific fixture: benchmark.py expects a prepared ``test.json``,
check_predictions.py hardcodes a couple of segment references, and
benchmark_udhr.py downloads one fixed archive.org clip. This script just takes
audio paths and a model directory and prints the transcription for each, reusing
the shared audio (``audio_utils.load_audio``) and inference
(``inference_utils.get_device`` / ``transcribe_waveform``) helpers.

Usage:
    python scripts/transcribe.py clip.wav
    python scripts/transcribe.py a.wav b.flac --model models/mms-latin-hf-best-full
    python scripts/transcribe.py clip.wav --orthography common   # strip macrons
    python scripts/transcribe.py clip.wav --raw                  # no normalization
"""

from pathlib import Path
from typing import List, Tuple

from audio_utils import load_audio
from inference_utils import get_device, transcribe_waveform
from orthography import normalize_text, to_common

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL = MODELS_DIR / "mms-latin"


def transcribe_files(
    audio_paths: List[str],
    model_path: str,
    orthography: str = "classical",
    normalize: bool = True,
) -> List[Tuple[str, str]]:
    """Transcribe each audio file with the model at ``model_path``.

    The model and processor are loaded once and reused for every clip. The model
    directory and every audio path are validated **before** the (slow) model load
    so a typo fails fast and legibly with ``FileNotFoundError`` instead of an
    opaque error deep inside transformers.

    Args:
        audio_paths: Paths to audio files readable by libsndfile.
        model_path: Path to a fine-tuned model directory (saved by
            ``finetune_mms.py``); it carries its own matching processor/vocab.
        orthography: ``"classical"`` (keep macrons) or ``"common"`` (strip them).
        normalize: When True, run each transcript through
            :func:`orthography.normalize_text` for the chosen orthography; when
            False, return the raw model output (only macron stripping is applied
            for ``orthography == "common"``).

    Returns:
        A list of ``(audio_path, transcript)`` pairs, in input order.

    Raises:
        FileNotFoundError: if the model directory or any audio file is missing.
    """
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    model_dir = Path(model_path)
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Model not found: {model_dir}. Train one with scripts/finetune_mms.py "
            "or pass --model <dir>."
        )

    paths = [Path(p) for p in audio_paths]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Audio file(s) not found: {missing}")

    device = get_device()
    print(f"Loading model from {model_dir}... (device: {device})")
    model = Wav2Vec2ForCTC.from_pretrained(str(model_dir))
    processor = Wav2Vec2Processor.from_pretrained(str(model_dir))
    model.eval()
    model.to(device)

    results: List[Tuple[str, str]] = []
    for path in paths:
        waveform = load_audio(path)
        text = transcribe_waveform(model, processor, device, waveform)
        if normalize:
            text = normalize_text(text, target_orthography=orthography)
        elif orthography == "common":
            text = to_common(text)
        results.append((str(path), text))
    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Transcribe audio with a fine-tuned Latin MMS model"
    )
    parser.add_argument("audio", nargs="+", help="Audio file(s) to transcribe")
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL),
        help="Path to a fine-tuned model directory",
    )
    parser.add_argument(
        "--orthography",
        type=str,
        default="classical",
        choices=["classical", "common"],
        help="Output orthography (default: classical, keeps macrons)",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Print the raw model output without text normalization",
    )
    args = parser.parse_args()

    try:
        results = transcribe_files(
            args.audio,
            args.model,
            orthography=args.orthography,
            normalize=not args.raw,
        )
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    # Label each line only when transcribing more than one file, so the common
    # single-file case prints just the transcript.
    print()
    for path, text in results:
        if len(results) > 1:
            print(f"{path}: {text}")
        else:
            print(text)


if __name__ == "__main__":
    main()
