#!/usr/bin/env python3
"""
LatinLLM Audio Utilities
Shared helpers for loading and preprocessing audio for ASR.

Centralizes the load -> mono -> resample pipeline so training (finetune_mms.py)
and evaluation (benchmark.py) handle audio identically and correctly.

Why this exists:
    The previous inline implementations resampled *before* collapsing channels
    and assumed a fixed channel layout. soundfile returns mono audio as a 1-D
    array and multi-channel audio as ``(frames, channels)``. Running a resampler
    on a ``(1, frames, channels)`` tensor resamples along the channel axis,
    silently corrupting any stereo / non-16kHz input. Converting to mono first
    avoids that whole class of bug.
"""

from typing import Union
from pathlib import Path

import numpy as np


def to_mono(waveform: np.ndarray) -> np.ndarray:
    """
    Collapse a waveform to a single (mono) channel.

    soundfile returns mono audio as a 1-D array of shape ``(frames,)`` and
    multi-channel audio as ``(frames, channels)``. Mono input is returned
    unchanged; multi-channel input is averaged across channels.

    Args:
        waveform: 1-D or 2-D ``(frames, channels)`` float array.

    Returns:
        1-D float32 mono waveform.
    """
    arr = np.asarray(waveform, dtype=np.float32)

    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        # soundfile layout is (frames, channels) -> average the channel axis.
        return arr.mean(axis=1).astype(np.float32)

    raise ValueError(f"Unexpected waveform shape {arr.shape}; expected 1-D or 2-D")


def load_audio(path: Union[str, Path], target_sr: int = 16000) -> np.ndarray:
    """
    Load an audio file as a 1-D float32 mono waveform at ``target_sr``.

    Uses soundfile for decoding (avoids the optional TorchCodec dependency) and
    torchaudio only when resampling is actually required.

    Args:
        path: Path to an audio file readable by libsndfile (wav/flac/ogg...).
        target_sr: Desired sample rate in Hz.

    Returns:
        1-D float32 mono waveform sampled at ``target_sr``.
    """
    import soundfile as sf

    waveform, sr = sf.read(str(path), dtype="float32")

    # Collapse to mono BEFORE resampling so the resampler operates on the time
    # axis, not the channel axis.
    waveform = to_mono(waveform)

    if sr != target_sr:
        import torch
        import torchaudio

        tensor = torch.from_numpy(np.ascontiguousarray(waveform)).unsqueeze(0)
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform = resampler(tensor).squeeze(0).numpy()

    return np.ascontiguousarray(waveform, dtype=np.float32)
