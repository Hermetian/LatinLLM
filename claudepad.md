# Claudepad — LatinLLM

Session memory for persisting context across compactions.
**Session Summaries** are newest-first at the top (keep 20; overflow to `oldpad.md`).
**Key Findings** are permanent and live at the bottom.

## Session Summaries

### 2026-06-17 — Maintenance pass: finish audio refactor, harden label encoding
- **Fixed the last channel-axis resampling bug.** `prepare_dataset.prepare_samples`
  still had the *original* buggy inline resample — it ran on a
  `(1, frames, channels)` tensor and resampled the **channel** axis, silently
  corrupting any stereo / non-16kHz clip (verified: stereo 8k → a 4-channel
  file). The `audio_utils` refactor had fixed training/eval but missed this
  third call site. Added `audio_utils.resample_waveform` + `prepare_waveform`
  (in-memory mono→resample), refactored `load_audio` onto them, and routed
  `prepare_samples` through `prepare_waveform`. Prepared clips are now always
  canonical mono 16 kHz.
- **Hardened the most fragile training logic.** Extracted the CRITICAL label
  encoder out of `collate_fn` into a pure `finetune_mms.encode_transcript(text,
  vocab)` (spaces→pipe `|`, unknown→`<unk>`, Latin vocab not Italian tokenizer)
  and pinned it with tests.
- **Tests:** 57 → **78** (added `TestResampleWaveform`, `TestPrepareWaveform`,
  `TestPrepareSamples`, and new `tests/test_finetune_encoding.py`). All green.
- **Cleanup:** removed a no-op `data_iter` line and unused `os`/`sys` imports in
  `prepare_dataset.py`; updated `ARCHITECTURE.md`.

### 2026-06-17 — Maintenance pass: test infra, audio bug, docs
- **Fixed broken test collection.** Bare `pytest` aborted because
  `scripts/test_predictions.py` matched `test_*.py` and loaded a non-existent
  model (`models/mms-latin-space-fix`) at import time. Added `pyproject.toml`
  (`testpaths = ["tests"]`) and renamed the script to `check_predictions.py`,
  turning it into a robust argparse CLI with sane defaults.
- **Fixed an audio-handling bug.** Training (`LatinASRDataset.__getitem__`) and
  evaluation (`benchmark.py`) resampled *before* collapsing channels and
  mishandled the channel axis, corrupting stereo / non-16kHz input. Extracted a
  shared `scripts/audio_utils.py` (`to_mono`, `load_audio`) that converts to
  mono first; both call sites now use it. Behavior is identical for the common
  mono-16kHz case.
- **Strengthened tests.** Added `tests/test_audio_utils.py`,
  `tests/test_data_prep.py`, `tests/test_benchmark_metrics.py`. Suite grew from
  29 → 57 tests, all green.
- **`split_data` no longer mutates its input** or the global RNG (uses a local
  `random.Random(seed)` on a copy).
- **Docs:** added `ARCHITECTURE.md`, refreshed README structure + a Development
  section, and `.gitignore` now excludes `*.log` (untracked 41 MB training logs
  were never tracked and stay out).

## Key Findings

- **Test scoping:** `pyproject.toml` sets `testpaths = ["tests"]`. Helper
  scripts under `scripts/` (e.g. `check_predictions.py`, `diagnose_warmstart.py`)
  load models at import and must never be collected — keep them prefixed with
  `check_`/`diagnose_`, not `test_`.
- **Audio pipeline:** never resample inline. Use `audio_utils.load_audio` for
  files and `audio_utils.prepare_waveform` for in-memory arrays (e.g. HF
  `audio["array"]`). Both collapse channels to mono *before* resampling —
  resampling a `(1, frames, channels)` tensor hits the channel axis and corrupts
  the clip. All three call sites (prep, train, eval) now share this. soundfile
  returns mono as 1-D and multi-channel as `(frames, channels)`.
- **CTC vocab quirk:** spaces are encoded as the pipe `|` (token 4), not the
  literal space token; `<pad>` (index 0) is the CTC blank. The encoder is
  `finetune_mms.encode_transcript(text, vocab)` — must use the 39-class Latin
  vocab, NOT the 183-class Italian processor tokenizer.
- **MPS is fragile:** CTC loss uses CPU fallback, fp16/masking/HF-eval are
  disabled, and `CTCTrainer` guards against NaN/Inf. See `ARCHITECTURE.md` and
  `AGENTS.md`.
- The real trained model on disk is `models/mms-latin-hf-best-full/`
  (`mms-latin-space-fix` no longer exists).
