"""Evaluation harness comparing Heuristic Baseline vs Cross-Validated ML Calibrator.

Reports standard automated scoring metrics:
  - QWK (Quadratic Weighted Kappa on 0.5-band discrete grid)
  - MAE (Mean Absolute Error in IELTS bands)
  - Pearson r
  - Within-±0.5-band accuracy (official human inter-rater tolerance)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import LeaveOneOut

from ielts_examiner.calibrator import (
    heuristic_speaking_scores,
    heuristic_writing_scores,
    make_speaking_calibrator,
    make_writing_calibrator,
    vectorize_speaking_rows,
    vectorize_writing_rows,
)
from ielts_examiner.features_speaking import extract_speaking_features
from ielts_examiner.features_writing import extract_writing_features
from ielts_examiner.rubric import (
    SPEAKING_CRITERIA,
    WRITING_CRITERIA,
    compute_overall_band,
    round_ielts_band,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def band_to_grid_int(band: float) -> int:
    """Map IELTS half-band in [1.0, 9.0] to integer bin in [2, 18] for QWK."""
    return int(round(round_ielts_band(band) * 2))


def compute_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    yt = np.array([round_ielts_band(v) for v in y_true], dtype=np.float64)
    yp = np.array([round_ielts_band(v) for v in y_pred], dtype=np.float64)

    qwk = cohen_kappa_score(
        [band_to_grid_int(v) for v in yt],
        [band_to_grid_int(v) for v in yp],
        weights="quadratic",
    )
    mae = float(np.mean(np.abs(yt - yp)))
    within_half = float(np.mean(np.abs(yt - yp) <= 0.5))
    r_val = float(pearsonr(yt, yp).statistic) if np.std(yp) > 0 and np.std(yt) > 0 else 0.0
    return {
        "qwk": round(float(qwk), 4),
        "mae": round(mae, 4),
        "pearson_r": round(r_val, 4),
        "within_0.5_acc": round(within_half, 4),
    }


def _load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_writing() -> Dict[str, Dict[str, float]]:
    rows = _load_jsonl(DATA_DIR / "writing_benchmark.jsonl")
    feat_dicts = [
        extract_writing_features(r["essay"], prompt=r.get("prompt", ""), task_type=r.get("task_type", "task2"))
        for r in rows
    ]
    X = vectorize_writing_rows(feat_dicts)
    y_crit = np.array([[float(r["scores"][c]) for c in WRITING_CRITERIA] for r in rows], dtype=np.float64)
    y_true_overall = [compute_overall_band(row) for row in y_crit]

    # 1. Heuristic baseline
    baseline_overall = [
        compute_overall_band(list(heuristic_writing_scores(f).values())) for f in feat_dicts
    ]

    # 2. Out-of-fold (Leave-One-Out) ML Calibrator
    loo = LeaveOneOut()
    cv_overall: List[float] = []
    for train_idx, test_idx in loo.split(X):
        cal = make_writing_calibrator().fit(X[train_idx], y_crit[train_idx])
        pred_crit = cal.predict_raw(X[test_idx])[0]
        pred_rounded = [round_ielts_band(v) for v in pred_crit]
        cv_overall.append(compute_overall_band(pred_rounded))

    return {
        "heuristic_baseline": compute_metrics(y_true_overall, baseline_overall),
        "ml_calibrator_loocv": compute_metrics(y_true_overall, cv_overall),
    }


def evaluate_speaking() -> Dict[str, Dict[str, float]]:
    rows = _load_jsonl(DATA_DIR / "speaking_benchmark.jsonl")
    feat_dicts = [
        extract_speaking_features(
            transcript=r["transcript"],
            prompt=r.get("prompt", ""),
            acoustic_override=r.get("acoustics"),
        )
        for r in rows
    ]
    X = vectorize_speaking_rows(feat_dicts)
    y_crit = np.array([[float(r["scores"][c]) for c in SPEAKING_CRITERIA] for r in rows], dtype=np.float64)
    y_true_overall = [compute_overall_band(row) for row in y_crit]

    baseline_overall = [
        compute_overall_band(list(heuristic_speaking_scores(f).values())) for f in feat_dicts
    ]

    loo = LeaveOneOut()
    cv_overall: List[float] = []
    for train_idx, test_idx in loo.split(X):
        cal = make_speaking_calibrator().fit(X[train_idx], y_crit[train_idx])
        pred_crit = cal.predict_raw(X[test_idx])[0]
        pred_rounded = [round_ielts_band(v) for v in pred_crit]
        cv_overall.append(compute_overall_band(pred_rounded))

    return {
        "heuristic_baseline": compute_metrics(y_true_overall, baseline_overall),
        "ml_calibrator_loocv": compute_metrics(y_true_overall, cv_overall),
    }


def main() -> None:
    print("=== IELTS Writing Benchmark (Leave-One-Out CV, n=16) ===")
    w_res = evaluate_writing()
    for name, metrics in w_res.items():
        print(f"  {name:22s} | QWK={metrics['qwk']:.3f} | MAE={metrics['mae']:.3f} | r={metrics['pearson_r']:.3f} | ±0.5 Acc={metrics['within_0.5_acc']*100:.1f}%")

    print("\n=== IELTS Speaking Benchmark (Leave-One-Out CV, n=14) ===")
    s_res = evaluate_speaking()
    for name, metrics in s_res.items():
        print(f"  {name:22s} | QWK={metrics['qwk']:.3f} | MAE={metrics['mae']:.3f} | r={metrics['pearson_r']:.3f} | ±0.5 Acc={metrics['within_0.5_acc']*100:.1f}%")


if __name__ == "__main__":
    main()
