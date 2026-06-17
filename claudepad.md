# Claudepad — LatinLLM

Session memory for persisting context across compactions.
**Session Summaries** are newest-first at the top (keep 20; overflow to `oldpad.md`).
**Key Findings** are permanent and live at the bottom.

## Session Summaries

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
- **Audio pipeline:** always load via `audio_utils.load_audio` (mono → 16 kHz).
  soundfile returns mono as 1-D and multi-channel as `(frames, channels)`.
- **CTC vocab quirk:** spaces are encoded as the pipe `|` (token 4), not the
  literal space token; `<pad>` (index 0) is the CTC blank.
- **MPS is fragile:** CTC loss uses CPU fallback, fp16/masking/HF-eval are
  disabled, and `CTCTrainer` guards against NaN/Inf. See `ARCHITECTURE.md` and
  `AGENTS.md`.
- The real trained model on disk is `models/mms-latin-hf-best-full/`
  (`mms-latin-space-fix` no longer exists).
