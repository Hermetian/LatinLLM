# LatinLLM Architecture

Latin Automatic Speech Recognition built by fine-tuning Meta's **MMS**
(`facebook/mms-1b-all`, a Wav2Vec2-CTC model) for Classical Latin. Italian is
used as the acoustic starting point because it is the closest living descendant
of Latin.

## High-level pipeline

```
Ken-Z/Latin-Audio (HF)                                   archive.org clip
        │                                                       │
        ▼                                                       ▼
prepare_dataset.py  ──►  data/processed/{train,validation,test}.json
        │                 + vocab.json (38-token char CTC vocab, classical)
        ▼
finetune_mms.py     ──►  models/mms-latin/ (adapter + Latin lm_head)
        │
        ▼
benchmark.py        ──►  WER / CER (classical & common)      benchmark_udhr.py
```

## Components (`scripts/`)

| Module | Responsibility |
|--------|----------------|
| `orthography.py` | Convert between **Classical** (macrons: ā ē ī ō ū ȳ) and **Common** (no macrons) Latin, normalize text, and build the character-level CTC vocabulary. |
| `audio_utils.py` | Shared audio pipeline: decode (soundfile, which avoids the optional TorchCodec dep) → **mono** → **resample to 16 kHz**. `prepare_waveform` is the in-memory entry point (used by data prep), `load_audio` wraps it for files (used by training/eval and the UDHR smoke test). Every call site collapses channels **before** resampling, so behavior is identical and the channel-axis-resampling bug class is impossible. |
| `inference_utils.py` | Shared inference helpers: `get_device()` (prefers CUDA → **MPS** → CPU, and enables the MPS CPU-fallback), `ctc_greedy_decode()` (pure best-path CTC decode: collapse repeats, drop blank, `\|` → space), and `transcribe_waveform()` (the one forward-pass-and-decode body every "give me the transcript" path runs). Used by every inference script so they all use the GPU when available and decode identically. |
| `prepare_dataset.py` | Download the HF dataset, normalize transcripts, filter by duration, deduplicate, split 80/10/10, write **canonical mono 16 kHz** clips (via `audio_utils.prepare_waveform`), and emit JSON splits + `vocab.json`. |
| `finetune_mms.py` | Two-phase adapter fine-tuning with a custom CTC trainer (see below). |
| `benchmark.py` | Evaluate the Italian baseline and/or a fine-tuned model on the chosen device (`inference_utils.get_device`); report WER/CER in both orthographies via `jiwer`. Both transcribers share one `_ctc_transcribe` body (load clip → `inference_utils.transcribe_waveform`); `evaluate_model` is the device-free aggregation loop (pluggable `transcribe_fn`). |
| `transcribe.py` | User-facing CLI: transcribe one or more arbitrary audio files with a fine-tuned model. The simplest inference entry point — unlike `benchmark.py`/`check_predictions.py`/`benchmark_udhr.py` it needs no prepared dataset or fixed fixtures. Validates the model dir and audio paths up front, then reuses `audio_utils.load_audio` + `inference_utils.transcribe_waveform`. |
| `benchmark_udhr.py` | Lightweight smoke test against a single archive.org Latin clip (shares `audio_utils`/`inference_utils`, including `transcribe_waveform`). |
| `check_predictions.py` | Ad-hoc utility to confirm a model emits word boundaries (spaces), via `inference_utils.ctc_greedy_decode`. Not a unit test. |
| `diagnose_warmstart.py` | Diagnostic for lm_head warm-start / blank-bias behavior. |

## Vocabulary & orthography

- The model is **character-level CTC**. `vocab.json` holds **38 tokens** for
  classical orthography: five special tokens (`<pad>=0`, `<s>`, `</s>`, `<unk>`,
  `|`) plus the 26 Latin letters, the six macron vowels (`ā ē ī ō ū ȳ`) and an
  apostrophe. Common orthography is 32 (the six macrons are dropped). There is
  **no literal space token** — a space is *only* ever the `|` delimiter.
- `<pad>` (index 0) doubles as the **CTC blank** token.
- Word boundaries are encoded as the pipe `|` (token 4), the Wav2Vec2
  convention; the decoder converts `|` back into a space. Training labels encode
  spaces as `|`, **not** the literal space token. `build_ctc_vocabulary`
  therefore excludes the space character from the vocabulary, so the head has no
  dead, never-trained output class.
- Two orthography targets are supported throughout: `classical` (keeps macrons)
  and `common` (strips them). The dataset ships in Classical orthography.

## Fine-tuning design (`finetune_mms.py`)

- **Frozen base, trained adapter.** The MMS base is frozen; only the Italian
  adapter layers (~2.5M params) and a freshly initialized Latin `lm_head`
  (1280 → 38) are trained. The new head uses Xavier init with a strongly
  negative blank bias (−5.0) to discourage early CTC collapse to all-blank.
- **Two-phase schedule.** Phase 1 trains the `lm_head` only (adapters frozen) so
  it learns the Latin output mapping; `UnfreezeAdaptersCallback` then unfreezes
  the adapters for phase 2. Separate learning rates / weight decay are applied
  to the head vs. adapter parameter groups.
- **`CTCTrainer`.** A `Trainer` subclass computes CTC loss manually with guards:
  logits are clamped to ±50, NaN/Inf logits and losses fall back to the last
  valid loss, and `zero_infinity=True` is used. This keeps training stable on
  Apple MPS where the stock path is fragile.

## Apple MPS notes

macOS GPU (MPS) support is the primary local target and is quirky (see
`AGENTS.md` for the from-source PyTorch build). The training code works around
several issues: CTC loss runs on CPU via `PYTORCH_ENABLE_MPS_FALLBACK=1`,
time/feature masking is disabled, fp16 is disabled, attention masks are omitted
in the collator (boolean-indexing crashes), and HF evaluation is disabled during
training (it produced NaNs) — evaluation is done separately via `benchmark.py`.

## Data layout

```
data/
├── processed/
│   ├── train.json / validation.json / test.json   # [{audio, sentence, ...}]
│   ├── vocab.json                                  # CTC vocabulary
│   └── segments/*.wav                              # 16 kHz clips (gitignored)
├── test/udhr_sample/                               # UDHR smoke-test fixture
└── cache/                                          # HF download cache (gitignored)
models/                                             # trained models (gitignored)
```

## Testing

The unit suite (`tests/`) covers the pure, dependency-light logic — orthography
conversions (including the no-space-token vocab contract), the audio
mono/resample helpers, `prepare_samples` audio writing, dataset split/dedup, the
CTC label-encoding contract (`encode_transcript` / `encode_and_pad_labels`), the
training collator `collate_fn` (its MPS workarounds — no attention mask, float32
input, `-100` label padding — exercised against a locally-built processor, no
model download), the device-selection, greedy-CTC-decode and `transcribe_waveform`
helpers (`inference_utils`; the last driven by fake model/processor objects so the
forward→argmax→decode wiring is pinned with no model), the `transcribe.py` CLI's
fail-fast model/audio validation, the WER/CER
metric wrappers, and the `benchmark.evaluate_model` aggregation loop (driven by a
fake `transcribe_fn`, so no model is needed). A `test_requirements.py` guard
AST-scans every `scripts/*.py` for its third-party imports (including lazy
in-function ones) and asserts each is declared in `requirements.txt`, so the
dependency list can't silently drift out of sync. The suite runs without
network, audio fixtures, or model downloads (it builds tiny in-memory clips on
the fly). Run it with `pytest` from the repo root (`pyproject.toml` scopes
collection to `tests/`).
