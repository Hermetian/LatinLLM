#!/usr/bin/env python3
"""
Quick manual check that a fine-tuned model emits word boundaries (spaces).

This is an ad-hoc debugging utility, not part of the automated test suite
(hence the ``check_`` rather than ``test_`` prefix). It manually CTC-decodes a
couple of sample clips using the Latin vocabulary and reports whether the
predictions contain spaces.

Usage:
    python scripts/check_predictions.py
    python scripts/check_predictions.py --model models/mms-latin-hf-best-full
"""

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from audio_utils import load_audio

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# (audio file, reference transcription) pairs used for the spot check.
DEFAULT_SAMPLES = [
    ("sample_022966.wav", "dē vīrō corōnātō"),
    ("sample_005714.wav", "quid est catilīna"),
]


def ctc_decode(predicted_ids, id_to_char) -> str:
    """Greedy CTC decode: collapse repeats, drop blanks, map '|' to space."""
    chars = []
    prev_id = -1
    for token_id in predicted_ids:
        if token_id != prev_id and token_id != 0:  # skip repeats and blank/pad
            char = id_to_char.get(token_id, "?")
            chars.append(" " if char == "|" else char)
        prev_id = token_id
    return "".join(chars)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=str,
        default=str(MODELS_DIR / "mms-latin"),
        help="Path to a fine-tuned model directory",
    )
    parser.add_argument(
        "--vocab",
        type=str,
        default=str(PROCESSED_DIR / "vocab.json"),
        help="Path to the Latin vocab.json",
    )
    parser.add_argument(
        "--segments-dir",
        type=str,
        default=str(PROCESSED_DIR / "segments"),
        help="Directory containing the sample .wav files",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        print("Train one with scripts/finetune_mms.py or pass --model <dir>.")
        return

    vocab_path = Path(args.vocab)
    if not vocab_path.exists():
        print(f"Vocab not found: {vocab_path}. Run scripts/prepare_dataset.py first.")
        return

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab_data = json.load(f)
    latin_vocab = vocab_data.get("vocabulary", vocab_data)
    id_to_char = {v: k for k, v in latin_vocab.items()}

    print(f"Loading model from {model_path}...")
    model = Wav2Vec2ForCTC.from_pretrained(str(model_path))
    processor = Wav2Vec2Processor.from_pretrained(str(model_path))
    model.eval()

    segments_dir = Path(args.segments_dir)
    print("Testing predictions for word boundaries:")
    print("=" * 60)

    for file_name, reference in DEFAULT_SAMPLES:
        audio_path = segments_dir / file_name
        if not audio_path.exists():
            print(f"File not found: {audio_path}")
            continue

        waveform = load_audio(audio_path)
        inputs = processor(waveform, sampling_rate=16000, return_tensors="pt")

        with torch.no_grad():
            logits = model(inputs.input_values).logits

        predicted_ids = torch.argmax(logits, dim=-1)[0].tolist()
        prediction = ctc_decode(predicted_ids, id_to_char)

        print(f"File: {os.path.basename(str(audio_path))}")
        print(f"Reference:  {reference}")
        print(f"Prediction: {prediction}")
        print(f"Has spaces: {' ' in prediction}")
        print()


if __name__ == "__main__":
    main()
