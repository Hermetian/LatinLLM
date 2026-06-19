# Claudepad — LatinLLM

Session memory for persisting context across compactions.
**Session Summaries** are newest-first at the top (keep 20; overflow to `oldpad.md`).
**Key Findings** are permanent and live at the bottom.

## Session Summaries

### 2026-06-19 07:51 UTC — Maintenance pass: user-facing transcribe CLI + unify inference body
- **Feature: new `scripts/transcribe.py`** — the simplest inference entry point.
  Every existing inference script needs a fixture (`benchmark.py` → `test.json`,
  `check_predictions.py` → hardcoded segment refs, `benchmark_udhr.py` →
  a downloaded archive.org clip), so there was no way to just transcribe an
  arbitrary file. The new CLI takes audio path(s) + `--model`, picks the device
  (cuda→mps→cpu), and prints transcripts. Flags: `--orthography classical|common`,
  `--raw`. Validates the model dir AND all audio paths *up front* (fail-fast
  `FileNotFoundError`) before the slow model load.
- **Refactor: unified the last duplicated inference body.** Extracted
  `inference_utils.transcribe_waveform(model, processor, device, waveform, sr=16000)`
  — the process→forward→argmax→`processor.decode` block that existed as
  near-copies in `benchmark._ctc_transcribe` and `benchmark_udhr.transcribe_mms_italian`.
  Both now call it (and so does the new CLI), so all three decode identically.
  Removed the now-unused `import torch` from both benchmark scripts.
- **Nit:** `benchmark.load_test_data`'s `num_samples: int = None` → `Optional[int]`
  (matches the earlier `download_dataset` fix; added `Optional` to the import).
- **Wet-tested for real.** Ran `transcribe.py` (offline) against the on-disk
  3.86 GB `models/mms-latin-hf-best-full/` on real segments — loaded on **MPS**,
  good output (e.g. ref "dardanidēs contrā furit" → "dar danidēs contrā furit";
  "vāde ait ō fēlīx nātī pietāte" → "vad ait ō felīx nātī pietāte"). Verified
  single-file (bare transcript) vs multi-file (path-prefixed) output, `--orthography
  common` (macrons stripped), and both `FileNotFoundError` paths.
- **Tests:** 122 → **131**. `TestTranscribeWaveform` (5, fake model/processor pin
  the argmax/row-0/device/sampling-rate wiring) + `tests/test_transcribe.py` (4,
  fail-fast validation, hermetic — no model load). Docs: README (Quick Start +
  Transcription section + structure), ARCHITECTURE.md (components + testing).

### 2026-06-18 — Maintenance pass: pin collate_fn (the fragile training collator)
- **Coverage: `finetune_mms.collate_fn` was untested** despite ARCHITECTURE.md
  flagging it as the most fragile part of training — it bakes in several silent
  Apple-MPS workarounds plus the CTC label contract, so a "helpful" tweak breaks
  training without erroring. Added `tests/test_collate_fn.py` (11 tests) pinning:
  - **no `attention_mask` key** — the collator omits it (boolean-indexing the
    mask crashes MPS); output is exactly `{input_values, labels}`;
  - **float32 batch out** even from float64 source audio (fp16 disabled on MPS);
  - **labels right-padded with `-100`**, NOT the literal `<pad>` id (which CTC
    treats as the blank); content equals `encode_transcript`, spaces → `|`;
  - **masking keys off the vocab's actual `<pad>` id**, not a hardcoded 0 (a
    vocab with `<pad>`=7 and a real char at id 0 proves it);
  - **audio↔label row pairing preserved** under distinct clip lengths;
  - **empty transcript → an all-`-100` row** (CTC target length 0);
  - **NaN/Inf audio is scrubbed** to finite before the forward pass;
  - **out-of-range label fails fast** (a too-small vocab raises `ValueError`
    instead of crashing CTC loss deep in the backward pass).
- **Hermetic:** builds a real `Wav2Vec2Processor` locally (feature extractor +
  a tiny CTC tokenizer over a temp vocab), mirroring `setup_model_and_processor`
  exactly but with NO 1B-model download. (`collate_fn` only ever touches the
  feature-extractor half; labels go through the Latin vocab, not the tokenizer.)
- **Review-hardened:** a /code-review pass caught that the original float32 test
  was tautological (the feature extractor already returns float32) and that the
  vocab-driven pad-id masking + row pairing were unpinned; all three were
  strengthened/added.
- **Tests:** 111 → **122**, all green. Docs: ARCHITECTURE.md testing paragraph.

### 2026-06-18 — Maintenance pass: requirements sync, benchmark dedup, evaluate_model tests
- **Bug: `requirements.txt` out of sync with actual imports.** `pandas` and
  `huggingface_hub` are imported directly by `prepare_dataset.py` but were NOT
  listed — a fresh `pip install -r requirements.txt` then `prepare_dataset.py`
  crashes with `ModuleNotFoundError`. Added both (with version floors). Removed
  three declared-but-never-imported packages (`librosa`, `rich`, `datasets`;
  `datasets` is only a transitive dep of `evaluate`/`transformers`). Pinned by a
  new `tests/test_requirements.py` that AST-scans every `scripts/*.py` for its
  third-party imports (including lazy in-function ones like `import pandas`) and
  asserts each is declared — so the list can't silently rot again.
- **Refactor: killed the duplicated inference body in `benchmark.py`.**
  `transcribe_mms_baseline` and `transcribe_finetuned` had ~identical load→
  forward→argmax→decode blocks; extracted `_ctc_transcribe(model, processor,
  device, audio_path)`. Both now differ only in how they load/cache the model.
  Behavior identical (verified by import + source inspection).
- **Coverage: `benchmark.evaluate_model` was untested** despite being the core
  benchmark loop. It takes a pluggable `transcribe_fn`, so it's fully testable
  with a fake transcriber — no model/audio/network. Added `TestEvaluateModel`
  (7 tests): perfect/empty/erroring transcribers, the classical-vs-common macron
  distinction, the 10-sample prediction cap, and the empty-test-set guard.
- **Bug: empty test set → `np.mean([]) == nan`** (RuntimeWarning + invalid JSON
  on save). Guarded with a `_mean` helper that returns `0.0` for an empty list
  and coerces to a plain `float`.
- **Nit:** fixed `download_dataset`'s mistyped `int = None` / `str = None`
  annotations to `Optional[...]` (pure annotation, no runtime change).
- **Tests:** 101 → **111**, all green (7 `evaluate_model` + 3 `test_requirements`).
  Docs: ARCHITECTURE.md (benchmark row + testing paragraph) updated.

### 2026-06-18 02:11 UTC — Maintenance pass: vocab space-token bug, MPS inference, shared inference utils
- **Bug: spurious literal-space token in the CTC vocab.** `build_ctc_vocabulary`
  added a `" "` token (id 5) *alongside* the `|` delimiter, but `encode_transcript`
  maps every space to `|` — so the space token was a dead, never-trained output
  class (vocab 39 instead of 38 classical / 33 vs 32 common). It also contradicted
  ARCHITECTURE.md (which describes special+letters+macrons, yet counted 39). Fixed
  by excluding space from the token set (`token_chars = ... - {" "}`).
- **Same bug, sibling call site (caught by /code-review).** `finetune_mms.create_latin_vocabulary`'s
  no-file fallback also baked a space into its char list. Fixed so both builders
  now produce the identical 38-token, space-less vocab (cross-checked in tests).
- **Bug: `benchmark_udhr.py` was broken here.** It used `torchaudio.load`, which
  needs the optional `torchcodec` (not installed) — the very reason `audio_utils`
  decodes with soundfile. Routed it through the shared `audio_utils.load_audio`
  (soundfile has MP3 support here), removing the last non-unified audio loader.
- **MPS for inference.** Inference (`benchmark.py`, `benchmark_udhr.py`,
  `check_predictions.py`) only ever used cuda/cpu — never MPS, the project's primary
  platform. Added `scripts/inference_utils.py` with `get_device()` (cuda→mps→cpu,
  sets `PYTORCH_ENABLE_MPS_FALLBACK`) + a pure, tested `ctc_greedy_decode()`
  (extracted from check_predictions). Wet-tested a real conv+linear forward on MPS.
- **Hardening:** extracted `encode_and_pad_labels` (pure, range-guarded) out of the
  noisy `collate_fn` debug block (removed the `_DEBUG_BATCH_COUNT` global + per-batch
  prints); removed dead `os`/`sys` imports in 3 scripts; fixed test env-var leakage.
- **Tests:** 79 → **101** (new `tests/test_inference_utils.py`; vocab no-space +
  exact-composition tests; `encode_and_pad_labels` tests; fallback no-space test).
  All green. Docs: ARCHITECTURE.md updated (38-token vocab, inference_utils row).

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
  returns mono as 1-D and multi-channel as `(frames, channels)`. There is now a
  *fourth* call site: `benchmark_udhr.py` also uses `audio_utils.load_audio`
  (its old `torchaudio.load` needed the uninstalled `torchcodec`).
- **CTC vocab quirk:** spaces are encoded as the pipe `|` (token 4), NOT a
  literal space token — the vocab has **no space token at all** (it was a dead
  class; removed from both `orthography.build_ctc_vocabulary` and
  `finetune_mms.create_latin_vocabulary`). Sizes: **38** classical / **32**
  common. `<pad>` (index 0) is the CTC blank. The encoder is
  `finetune_mms.encode_transcript(text, vocab)` (batch: `encode_and_pad_labels`)
  — must use the Latin vocab, NOT the 183-class Italian processor tokenizer.
  *Migration:* re-running `prepare_dataset.py` regenerates a 38-token vocab whose
  char ids differ from the old 39-token one, so old models trained on the 39-token
  vocab must be retrained (a model + its vocab are a matched pair; the model dir
  saves its own vocab). `data/processed/vocab.json` is gitignored, so nothing
  inconsistent is committed.
- **Inference device:** use `inference_utils.get_device()` (cuda→mps→cpu, sets
  `PYTORCH_ENABLE_MPS_FALLBACK`) everywhere we run a model for inference; MPS
  forward passes are fine (only CTC *loss* needs the CPU fallback). Greedy decode
  helper is `inference_utils.ctc_greedy_decode`. The shared
  forward-pass-and-decode body is `inference_utils.transcribe_waveform(model,
  processor, device, waveform, sr=16000)` — used by `benchmark.py`,
  `benchmark_udhr.py` and the `transcribe.py` CLI (uses `processor.decode`);
  `check_predictions.py` keeps its own manual `ctc_greedy_decode` path on purpose
  (it inspects raw decoding). The user-facing single-file/multi-file transcription
  entry point is `scripts/transcribe.py`.
- **MPS is fragile (training):** CTC loss uses CPU fallback, fp16/masking/HF-eval
  are disabled, and `CTCTrainer` guards against NaN/Inf. See `ARCHITECTURE.md` and
  `AGENTS.md`.
- The real trained model on disk is `models/mms-latin-hf-best-full/`
  (`mms-latin-space-fix` no longer exists).
