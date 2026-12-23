# NaijaBand — IELTS Speaking & Writing AI Examiner

An applied ML system and API for **rubric-calibrated IELTS Speaking & Writing evaluation**, specifically engineered for Nigerian test-takers (IELTS Academic & General Training).

## Why this exists
- Nigerian candidates spend **₦250k–₦400k+** per IELTS registration. A realistic, rubric-calibrated examiner that accurately predicts band scores and flags exact +0.5 band improvements prevents costly retakes.
- Generic LLM wrappers fail in two key ways:
  1. **Uncalibrated scoring** (inflating Band 5.5 essays to 7.0 or giving generic praise).
  2. **Accent & dialect bias** (penalizing valid Nigerian English accents/British spelling while missing real fluency pauses or informal register slips).

## System Architecture

```text
Writing Submission (Prompt + Essay)
  ├─> Linguistic & Structural Feature Extractor (AWL, Guiraud's R, syntax, cohesion, prompt relevance)
  ├─> Nigerian-Academic Register & Grammar Diagnostics (Commonwealth-spelling safe)
  └─> Calibrated Multi-Criterion ML Regressor (TA/TR, CC, LR, GRA) -> Official Half-Band Rounding

Speaking Submission (WAV Audio + Transcript / ASR)
  ├─> Acoustic DSP Feature Extractor (RMS VAD, WPM, articulation rate, hesitations, pitch/energy dynamics)
  ├─> Disfluency, Lexical & Syntactic Analyzer (fillers, repetitions, clause variety)
  └─> Accent-Fair Multi-Criterion ML Regressor (FC, LR, GRA, Pronunciation) -> Official Half-Band Rounding
```

## Project Layout
- `src/ielts_examiner/rubric.py` — Official IELTS half-band rounding, 4-criterion schemas, and Nigerian-English register rules.
- `src/ielts_examiner/features_writing.py` — Writing NLP/statistical feature engineering + diagnostics.
- `src/ielts_examiner/features_speaking.py` — Real WAV acoustic DSP (VAD, pause structure, speech rate) + transcript fluency features.
- `src/ielts_examiner/calibrator.py` — Trainable scikit-learn multi-output rubric calibrator + model persistence.
- `src/ielts_examiner/examiner.py` — End-to-end Writing & Speaking examiner with targeted `+0.5 band` coaching plans and pluggable LLM feedback hook.
- `src/ielts_examiner/api.py` — FastAPI backend (`/v1/writing/score`, `/v1/speaking/score`, `/v1/prompts`, `/health`).
- `data/` — Seed labeled Writing & Speaking benchmark datasets (`JSONL`).
- `ml/train_calibrator.py` — Cross-validated training pipeline saving `models/*.joblib`.
- `ml/evaluate.py` — Benchmark suite reporting **Quadratic Weighted Kappa (QWK)**, MAE, Pearson *r*, and within-±0.5-band accuracy.

## Quickstart

```bash
# Train calibrated models on the seed benchmark
.venv/bin/python ml/train_calibrator.py

# Run baseline vs calibrated ML benchmark (QWK, MAE, ±0.5 accuracy)
.venv/bin/python ml/evaluate.py

# Run test suite
.venv/bin/pytest -v

# Start API server
.venv/bin/uvicorn ielts_examiner.api:app --reload --port 8080
```

## Roadmap to v1 Product & Portfolio Polish
1. **Phase 1 (Built here):** Feature engineering, WAV acoustic DSP, rubric calibrator, QWK evaluation harness, FastAPI API, and unit tests.
2. **Phase 2 (Real Data & Fine-Tuning):** Ingest public IELTS essay datasets (e.g., Kaggle/HuggingFace IELTS Writing) + AfriSpeech-200 / Whisper ASR with word-level timestamps & confidence, then fine-tune a small open LLM (LoRA/DPO) for rubric-grounded explanations.
3. **Phase 3 (Web MVP & Monetization):** Deploy web frontend (timed Writing editor + browser microphone Speaking simulator) with Paystack pay-per-pack / mock exam bundles.
