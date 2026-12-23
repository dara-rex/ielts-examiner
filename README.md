# NaijaBand — IELTS Speaking & Writing AI Examiner

An end-to-end applied ML system, evaluation suite, and web application for **rubric-calibrated IELTS Speaking & Writing evaluation**, specifically engineered for Nigerian test-takers.

## Why this exists
- Nigerian candidates spend **₦250k–₦400k+** per IELTS registration. An accurate, rubric-calibrated mock examiner prevents costly retakes by exposing exact criterion bottlenecks before exam day.
- Generic LLM wrappers fail in two key ways:
  1. **Uncalibrated scoring** (inflating Band 5.5 essays to 7.0 with vague praise).
  2. **Accent & dialect bias** (penalizing valid Nigerian accents or British/Commonwealth spelling while missing real pause/hesitation patterns or academic-register slips).

## Real Held-Out Benchmark Results

### IELTS Writing Task 2 (`n = 9,832` train / `n = 491` unseen test essays)
Trained on [`chillies/IELTS-writing-task-2-evaluation`](https://huggingface.co/datasets/chillies/IELTS-writing-task-2-evaluation) and evaluated on the official held-out test split (zero data leakage, <10ms CPU inference):

| Model | QWK | MAE (Bands) | Pearson *r* | Within ±0.5 Band | Within ±1.0 Band |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Heuristic Baseline (rule-based) | 0.131 | 1.243 | 0.317 | 36.2% | 56.8% |
| Engineered Features (`RidgeCV`, 15 signals) | 0.406 | 0.955 | 0.491 | 44.6% | 69.0% |
| **Hybrid Ensemble (`TF-IDF` word+char + `HistGradientBoosting`)** | **0.650** | **0.731** | **0.733** | **58.0%** | **82.5%** |

### IELTS Speaking (`n = 14` seed benchmark, Leave-One-Out CV)
| Model | QWK | MAE (Bands) | Pearson *r* | Within ±0.5 Band |
| :--- | :---: | :---: | :---: | :---: |
| Heuristic Baseline | 0.906 | 0.357 | 0.927 | 85.7% |
| **ML Calibrator (`RidgeCV`, acoustic + fluency features)** | **0.969** | **0.179** | **0.976** | **100.0%** |

## System Architecture

```text
Writing Submission (Prompt + Essay)
  ├─> 15 Linguistic & Structural Signals (Guiraud's R, AWL, syntax, prompt overlap, mechanics)
  ├─> Nigerian-Academic Register Checker (accepts valid Commonwealth spelling)
  ├─> Hybrid Ensemble (Word/Char TF-IDF Ridge + HistGradientBoosting) -> 4 IELTS Criteria
  └─> Rubric-Anchored Sentence Upgrades (Gemini API optional, deterministic fallback offline)

Speaking Submission (Browser 16-bit WAV / Audio Upload + Transcript / Whisper ASR)
  ├─> Acoustic DSP (RMS VAD, WPM, articulation rate, pause ratio, >1s hesitations, energy dynamics)
  ├─> Whisper ASR (`faster-whisper`) word timings + 15% trimmed-mean accent-fair intelligibility
  └─> Multi-Criterion Calibrated Regressor (FC, LR, GRA, Pronunciation) -> Official Half-Band
```

## Quickstart

```bash
# 1. Install dependencies
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 2. Download real IELTS dataset & train hybrid models
.venv/bin/python ml/train_calibrator.py

# 3. Run held-out ablation benchmark (QWK, MAE, Pearson r, ±0.5 / ±1.0 accuracy)
.venv/bin/python ml/evaluate.py

# 4. Run test suite
.venv/bin/pytest -v

# 5. Launch web app & API
.venv/bin/uvicorn ielts_examiner.api:app --reload --port 8080
```
