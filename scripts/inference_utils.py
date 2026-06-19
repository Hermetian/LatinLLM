#!/usr/bin/env python3
"""
LatinLLM Inference Utilities
Shared helpers for running a trained model: device selection and greedy CTC
decoding.

Why this exists:
    Inference (benchmark.py / benchmark_udhr.py / check_predictions.py) had three
    copies of ``device = "cuda" if torch.cuda.is_available() else "cpu"`` that
    silently ignored Apple MPS even though MPS is this project's primary local
    target (see ARCHITECTURE.md / AGENTS.md). Running a 1B-parameter model on CPU
    when an MPS GPU is available is needlessly slow. ``get_device`` centralizes the
    same cuda -> mps -> cpu preference the training script already uses.

    The greedy CTC decoder also lived only inside check_predictions.py with no
    tests. It is a small, pure function and the core of how token IDs become text,
    so it belongs in a shared, unit-tested place.

    ``transcribe_waveform`` is the shared "run the model on one clip" body. It
    previously existed as near-identical copies in benchmark.py and
    benchmark_udhr.py; centralizing it here means every inference path processes,
    forwards, argmaxes and decodes a waveform identically.
"""

import os
from typing import Dict, List, Sequence
import numpy as np


def get_device() -> str:
    """
    Pick the best available torch device for inference.

    Preference order matches the training script: CUDA, then Apple MPS, then CPU.
    When MPS is selected, ``PYTORCH_ENABLE_MPS_FALLBACK`` is defaulted to ``"1"``
    (via ``setdefault``, so an explicit value you exported is respected) so any op
    not yet implemented on MPS transparently falls back to CPU instead of crashing
    — the same workaround AGENTS.md documents for training.

    Returns:
        One of ``"cuda"``, ``"mps"`` or ``"cpu"``.
    """
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        # Enable the CPU fallback before any op runs; do it lazily here so callers
        # that only ever hit CPU/CUDA don't get the env var. setdefault leaves an
        # explicit user setting (even "0") untouched.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return "mps"
    return "cpu"


def ctc_greedy_decode(
    predicted_ids: Sequence[int],
    id_to_char: Dict[int, str],
    blank_id: int = 0,
    word_delimiter: str = "|",
) -> str:
    """
    Greedy (best-path) CTC decode of a sequence of token IDs.

    Applies the standard CTC collapse: drop repeated tokens, drop the blank, and
    map the word-delimiter token back to a space. This is the manual counterpart
    to ``Wav2Vec2Processor.decode`` and is used by check_predictions.py.

    Args:
        predicted_ids: Per-frame argmax token IDs (e.g. ``logits.argmax(-1)``).
        id_to_char: Mapping from token ID to its character / special token.
        blank_id: The CTC blank index (``<pad>`` == 0 for this project).
        word_delimiter: The token that represents a word boundary (``"|"``); it
            is rendered as a single space.

    Returns:
        The decoded transcript string.
    """
    chars: List[str] = []
    prev_id = None
    for token_id in predicted_ids:
        # Collapse repeats and skip the blank/pad token.
        if token_id != prev_id and token_id != blank_id:
            char = id_to_char.get(token_id, "?")
            chars.append(" " if char == word_delimiter else char)
        prev_id = token_id
    return "".join(chars)


def transcribe_waveform(
    model, processor, device, waveform: np.ndarray, sampling_rate: int = 16000
) -> str:
    """Run a loaded Wav2Vec2-CTC model on one in-memory waveform and decode it.

    The shared inference body for every "give me the transcript" path
    (benchmark.py, benchmark_udhr.py and the transcribe.py CLI): feature-extract
    the waveform, run a forward pass on ``device``, take the per-frame argmax, and
    let ``processor.decode`` apply the CTC collapse (drop repeats/blank, map the
    ``|`` delimiter back to a space). The caller owns loading/decoding the audio
    (see :func:`audio_utils.load_audio`) and putting ``model`` in eval mode.

    Args:
        model: A loaded ``Wav2Vec2ForCTC`` already moved to ``device``.
        processor: The matching ``Wav2Vec2Processor`` (its tokenizer/vocab must
            pair with ``model``; a fine-tuned model dir saves its own).
        device: Torch device string (e.g. from :func:`get_device`).
        waveform: 1-D mono float waveform sampled at ``sampling_rate``.
        sampling_rate: Sample rate of ``waveform`` in Hz.

    Returns:
        The decoded transcript string.
    """
    import torch

    inputs = processor(
        waveform, sampling_rate=sampling_rate, return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits

    predicted_ids = torch.argmax(logits, dim=-1)
    return processor.decode(predicted_ids[0])
