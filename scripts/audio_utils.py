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


def resample_waveform(
    waveform: np.ndarray, orig_sr: int, target_sr: int = 16000
) -> np.ndarray:
    """
    Resample a **1-D mono** waveform from ``orig_sr`` to ``target_sr``.

    Returns a contiguous float32 copy; a no-op (apart from the dtype/contiguity
    guarantee) when the rates already match. Input must already be mono — call
    :func:`to_mono` first, otherwise torchaudio would resample along the channel
    axis and corrupt the signal.

    Args:
        waveform: 1-D float array sampled at ``orig_sr``.
        orig_sr: Source sample rate in Hz.
        target_sr: Desired sample rate in Hz.

    Returns:
        1-D float32 waveform sampled at ``target_sr``.
    """
    arr = np.ascontiguousarray(waveform, dtype=np.float32)

    if orig_sr == target_sr:
        # ascontiguousarray aliases the input when it is already contiguous
        # float32; copy so the caller fully owns the result (honors the
        # "returns a copy" contract and avoids surprise in-place mutation).
        return arr.copy()

    import torch
    import torchaudio

    tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, frames) -> resample time axis
    resampler = torchaudio.transforms.Resample(orig_sr, target_sr)
    resampled = resampler(tensor).squeeze(0).numpy()
    return np.ascontiguousarray(resampled, dtype=np.float32)


def prepare_waveform(
    waveform: np.ndarray, orig_sr: int, target_sr: int = 16000
) -> np.ndarray:
    """
    Collapse a decoded waveform to mono, then resample to ``target_sr``.

    The in-memory counterpart of :func:`load_audio`: use it whenever you already
    hold a decoded waveform (e.g. a HuggingFace ``audio["array"]``) and need the
    same pipeline the file loader applies. Channels are collapsed **before**
    resampling so the resampler always operates on the time axis.

    Args:
        waveform: 1-D or 2-D ``(frames, channels)`` float array at ``orig_sr``.
        orig_sr: Source sample rate in Hz.
        target_sr: Desired sample rate in Hz.

    Returns:
        1-D float32 mono waveform sampled at ``target_sr``.
    """
    return resample_waveform(to_mono(waveform), orig_sr, target_sr)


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
    return prepare_waveform(waveform, sr, target_sr)
