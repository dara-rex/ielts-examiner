"""Train and export rubric-calibrated ML models for IELTS Writing (9,800+ real essays) and Speaking."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ielts_examiner.calibrator import (
    HybridWritingModel,
    make_speaking_calibrator,
    make_writing_calibrator,
    vectorize_speaking_rows,
    vectorize_writing_rows,
)
from ielts_examiner.features_speaking import extract_speaking_features
from ielts_examiner.features_writing import extract_writing_features
from ielts_examiner.rubric import SPEAKING_CRITERIA, WRITING_CRITERIA
from ml.download_datasets import load_clean_ielts_split

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_speaking_dataset() -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    rows = load_jsonl(DATA_DIR / "speaking_benchmark.jsonl")
    feats = [
        extract_speaking_features(
            transcript=r["transcript"],
            prompt=r.get("prompt", ""),
            acoustic_override=r.get("acoustics"),
        )
        for r in rows
    ]
    X = vectorize_speaking_rows(feats)
    y = np.array([[float(r["scores"][c]) for c in SPEAKING_CRITERIA] for r in rows], dtype=np.float64)
    return X, y, rows


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    train_rows = load_clean_ielts_split("train")
    print(f"Loaded {len(train_rows)} real IELTS Writing Task 2 training essays in {time.perf_counter()-t0:.1f}s")

    t1 = time.perf_counter()
    essays = [r["essay"] for r in train_rows]
    feats = [extract_writing_features(r["essay"], prompt=r["prompt"], task_type="task2") for r in train_rows]
    Xw = vectorize_writing_rows(feats)
    yw = np.array([[float(r["scores"][c]) for c in WRITING_CRITERIA] for r in train_rows], dtype=np.float64)
    print(f"Extracted 15 engineered features for {len(Xw)} essays in {time.perf_counter()-t1:.1f}s")

    # 1. Engineered-features RidgeCV calibrator
    w_cal = make_writing_calibrator().fit(Xw, yw)
    w_cal_path = MODEL_DIR / "writing_calibrator.joblib"
    w_cal.save(w_cal_path)
    print(f"Saved Writing RidgeCV calibrator -> {w_cal_path}")

    # 2. Hybrid TF-IDF + HistGradientBoosting ensemble
    t2 = time.perf_counter()
    w_hybrid = HybridWritingModel(blend_weight_text=0.55).fit(essays, Xw, yw)
    w_hybrid_path = MODEL_DIR / "writing_hybrid.joblib"
    w_hybrid.save(w_hybrid_path)
    print(f"Trained & saved Hybrid Writing ensemble in {time.perf_counter()-t2:.1f}s -> {w_hybrid_path}")

    # 3. Speaking calibrator
    Xs, ys, _ = build_speaking_dataset()
    s_cal = make_speaking_calibrator().fit(Xs, ys)
    s_path = MODEL_DIR / "speaking_calibrator.joblib"
    s_cal.save(s_path)
    print(f"Trained & saved Speaking calibrator on {len(Xs)} responses -> {s_path}")


if __name__ == "__main__":
    main()
