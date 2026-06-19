# LatinLLM

Latin Automatic Speech Recognition using fine-tuned MMS (Massively Multilingual Speech).

## Overview

LatinLLM fine-tunes Meta's MMS model for Classical Latin speech recognition. It uses Italian as a starting point (the closest living descendant of Latin) and trains on the [Ken-Z/Latin-Audio](https://huggingface.co/datasets/Ken-Z/Latin-Audio) dataset (~73 hours of macronized Latin audio).

## Features

- **Orthography Support**: Classical Latin (with macrons: ā, ē, ī, ō, ū) and Common Latin (without macrons)
- **Pre-built Dataset**: Uses Hugging Face's Latin-Audio dataset with macronized transcriptions
- **Efficient Fine-tuning**: Only trains adapter layers (~2.5M parameters)

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download and prepare dataset (uses a subset by default)
python scripts/prepare_dataset.py --num-samples 1000

# Run baseline benchmark (Italian adapter)
python scripts/benchmark.py --num-samples 50

# Fine-tune for Latin
python scripts/finetune_mms.py --epochs 10

# Evaluate fine-tuned model
python scripts/benchmark.py

# Transcribe your own audio with a fine-tuned model
python scripts/transcribe.py my_clip.wav --model models/mms-latin
```

## Project Structure

```
LatinLLM/
├── scripts/
│   ├── orthography.py        # Classical/Common Latin conversions + CTC vocab
│   ├── audio_utils.py        # Shared load → mono → 16kHz resample helper
│   ├── prepare_dataset.py    # Download & prepare Latin-Audio
│   ├── inference_utils.py    # Device selection + shared transcribe/decode helpers
│   ├── finetune_mms.py       # Fine-tune MMS for Latin (two-phase)
│   ├── benchmark.py          # Evaluate models (WER/CER)
│   ├── transcribe.py         # Transcribe arbitrary audio files (user-facing CLI)
│   ├── benchmark_udhr.py     # Quick single-clip smoke test
│   ├── check_predictions.py  # Manual word-boundary spot check
│   └── diagnose_warmstart.py # lm_head warm-start diagnostic
├── data/
│   ├── processed/            # Prepared training data + vocab.json
│   └── cache/                # HuggingFace dataset cache
├── models/                   # Trained models (gitignored)
├── tests/                    # Unit test suite
└── ARCHITECTURE.md           # System architecture overview
```

## Development

Run the unit test suite (no network or model downloads required) from the
repository root:

```bash
pytest
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for a detailed overview of the training
pipeline, CTC vocabulary, two-phase fine-tuning, and Apple MPS workarounds.

## Transcription

To transcribe your own audio with a fine-tuned model, use `transcribe.py` — the
simplest inference entry point (no prepared dataset or fixtures required):

```bash
# One file (prints just the transcript)
python scripts/transcribe.py clip.wav --model models/mms-latin-hf-best-full

# Several files at once (each line is prefixed with its path)
python scripts/transcribe.py a.wav b.flac --model models/mms-latin

# Strip macrons from the output, or print the raw model output
python scripts/transcribe.py clip.wav --orthography common
python scripts/transcribe.py clip.wav --raw
```

It picks the best device automatically (CUDA → Apple MPS → CPU) and accepts any
audio format libsndfile can decode (wav/flac/ogg/...).

## Orthography

Latin has two main written forms:

| System | Example | Description |
|--------|---------|-------------|
| Classical | "Arma virumque canō" | Macrons mark long vowels |
| Common | "Arma virumque cano" | No diacritics |

The dataset uses Classical orthography with macrons, which preserves vowel length information important for Latin poetry and pronunciation.

## Data Source

- **Dataset**: [Ken-Z/Latin-Audio](https://huggingface.co/datasets/Ken-Z/Latin-Audio) (Vox Classica)
- **Size**: ~73 hours, 8,400+ samples
- **Sources**: Dickinson College, Nuntii Latini, LibriVox, YouTube educators
- **License**: CC-BY-4.0

## Baseline

Using MMS with Italian adapter (untrained on Latin):
- Expected WER: 60-80%
- Expected CER: 20-40%

After fine-tuning, expect significant improvements similar to the Tironiculum project (4.13% WER).

## License

MIT
