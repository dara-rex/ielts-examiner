"""Train and export rubric-calibrated ML models for IELTS Writing and Speaking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ielts_examiner.calibrator import (
    make_speaking_calibrator,
    make_writing_calibrator,
    vectorize_speaking_rows,
    vectorize_writing_rows,
)
from ielts_examiner.features_speaking import extract_speaking_features
from ielts_examiner.features_writing import extract_writing_features
from ielts_examiner.rubric import SPEAKING_CRITERIA, WRITING_CRITERIA

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_writing_dataset() -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    rows = load_jsonl(DATA_DIR / "writing_benchmark.jsonl")
    feats = [
        extract_writing_features(r["essay"], prompt=r.get("prompt", ""), task_type=r.get("task_type", "task2"))
        for r in rows
    ]
    X = vectorize_writing_rows(feats)
    y = np.array([[float(r["scores"][c]) for c in WRITING_CRITERIA] for r in rows], dtype=np.float64)
    return X, y, rows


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

    Xw, yw, _ = build_writing_dataset()
    w_cal = make_writing_calibrator().fit(Xw, yw)
    w_path = MODEL_DIR / "writing_calibrator.joblib"
    w_cal.save(w_path)
    print(f"Trained Writing calibrator on {len(Xw)} essays -> {w_path}")

    Xs, ys, _ = build_speaking_dataset()
    s_cal = make_speaking_calibrator().fit(Xs, ys)
    s_path = MODEL_DIR / "speaking_calibrator.joblib"
    s_cal.save(s_path)
    print(f"Trained Speaking calibrator on {len(Xs)} responses -> {s_path}")


if __name__ == "__main__":
    main()
