"""Ablation benchmark comparing Heuristic vs Engineered RidgeCV vs Hybrid Ensemble.

Writing: evaluated on 491 held-out real IELTS Task 2 test essays (trained on ~9,800 train essays).
Speaking: evaluated via Leave-One-Out CV on the curated Speaking benchmark.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import LeaveOneOut

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ielts_examiner.calibrator import (
    HybridWritingModel,
    RubricCalibrator,
    heuristic_speaking_scores,
    heuristic_writing_scores,
    make_speaking_calibrator,
    vectorize_speaking_rows,
    vectorize_writing_rows,
)
from ielts_examiner.features_speaking import extract_speaking_features
from ielts_examiner.features_writing import extract_writing_features
from ielts_examiner.rubric import (
    SPEAKING_CRITERIA,
    compute_overall_band,
    round_ielts_band,
)
from ml.download_datasets import load_clean_ielts_split

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"


def band_to_grid_int(band: float) -> int:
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
    within_one = float(np.mean(np.abs(yt - yp) <= 1.0))
    r_val = float(pearsonr(yt, yp).statistic) if np.std(yp) > 0 and np.std(yt) > 0 else 0.0
    return {
        "qwk": round(float(qwk), 4),
        "mae": round(mae, 4),
        "pearson_r": round(r_val, 4),
        "within_0.5_acc": round(within_half, 4),
        "within_1.0_acc": round(within_one, 4),
    }


def _load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_writing_heldout() -> Dict[str, Dict[str, float]]:
    test_rows = load_clean_ielts_split("test")
    essays = [r["essay"] for r in test_rows]
    feat_dicts = [extract_writing_features(r["essay"], prompt=r["prompt"], task_type="task2") for r in test_rows]
    X_test = vectorize_writing_rows(feat_dicts)
    y_true = [float(r["overall_band"]) for r in test_rows]

    results: Dict[str, Dict[str, float]] = {}

    # 1. Heuristic baseline
    baseline_pred = [compute_overall_band(list(heuristic_writing_scores(f).values())) for f in feat_dicts]
    results["1_heuristic_baseline"] = compute_metrics(y_true, baseline_pred)

    # 2. Engineered-features RidgeCV
    ridge_path = MODEL_DIR / "writing_calibrator.joblib"
    if ridge_path.exists():
        cal = RubricCalibrator.load(ridge_path)
        raw_r = cal.predict_raw(X_test)
        pred_r = [compute_overall_band([round_ielts_band(v) for v in row]) for row in raw_r]
        results["2_features_ridge_cv"] = compute_metrics(y_true, pred_r)

    # 3. Hybrid TF-IDF + HistGradientBoosting ensemble
    hybrid_path = MODEL_DIR / "writing_hybrid.joblib"
    if hybrid_path.exists():
        hyb = HybridWritingModel.load(hybrid_path)
        raw_h = hyb.predict_raw(essays, X_test)
        pred_h = [compute_overall_band([round_ielts_band(v) for v in row]) for row in raw_h]
        results["3_hybrid_tfidf_hgb"] = compute_metrics(y_true, pred_h)

    return results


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
        "1_heuristic_baseline": compute_metrics(y_true_overall, baseline_overall),
        "2_ml_calibrator_loocv": compute_metrics(y_true_overall, cv_overall),
    }


def main() -> None:
    print("=== IELTS Writing Held-Out Test Benchmark (HuggingFace real test set) ===")
    w_res = evaluate_writing_heldout()
    for name, m in w_res.items():
        print(
            f"  {name:24s} | QWK={m['qwk']:.3f} | MAE={m['mae']:.3f} | r={m['pearson_r']:.3f} "
            f"| ±0.5 Acc={m['within_0.5_acc']*100:.1f}% | ±1.0 Acc={m['within_1.0_acc']*100:.1f}%"
        )

    print("\n=== IELTS Speaking Benchmark (Leave-One-Out CV, n=14) ===")
    s_res = evaluate_speaking()
    for name, m in s_res.items():
        print(
            f"  {name:24s} | QWK={m['qwk']:.3f} | MAE={m['mae']:.3f} | r={m['pearson_r']:.3f} "
            f"| ±0.5 Acc={m['within_0.5_acc']*100:.1f}% | ±1.0 Acc={m['within_1.0_acc']*100:.1f}%"
        )


if __name__ == "__main__":
    main()
