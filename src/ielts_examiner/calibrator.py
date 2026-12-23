"""Rubric-calibrated ML models and transparent heuristic baselines for IELTS scoring.

Includes:
  - Transparent rule-based baselines (Writing & Speaking)
  - RubricCalibrator: multi-output RidgeCV on engineered rubric features
  - HybridWritingModel: TF-IDF (word + char n-grams) Ridge blended with a
    HistGradientBoostingRegressor on 15 engineered linguistic features
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features_speaking import SPEAKING_FEATURE_ORDER, speaking_feature_vector
from .features_writing import WRITING_FEATURE_ORDER, writing_feature_vector
from .rubric import SPEAKING_CRITERIA, WRITING_CRITERIA, round_ielts_band


def heuristic_writing_scores(features: Dict[str, float]) -> Dict[str, float]:
    """Transparent rule-based baseline for IELTS Writing (used as pre-calibration baseline)."""
    len_adeq = features["length_adequacy"]
    rel = features["prompt_relevance"]
    coh = features["cohesion_balance"]
    guiraud = features["guiraud_r"]
    awl = features["awl_ratio"]
    sub = features["subordinator_density"]
    sent_std = features["sentence_len_std"]
    slips = features["register_slip_rate"]
    gram_err = features["grammar_error_proxy"]
    rep = features["repetition_ratio"]

    tr = 3.8 + 2.1 * min(1.0, len_adeq) + 2.2 * rel + 1.0 * coh
    if len_adeq < 0.75:
        tr -= 1.2

    cc = 3.6 + 2.4 * coh + 0.35 * min(sub, 4.5) + 0.12 * min(sent_std, 10.0) - 0.15 * max(0.0, rep - 0.20) * 10
    lr = 2.8 + 0.32 * min(guiraud, 12.0) + 12.0 * min(awl, 0.14) - 0.35 * slips - 2.0 * max(0.0, rep - 0.22)
    gra = 4.2 + 0.38 * min(sub, 5.0) + 0.16 * min(sent_std, 10.0) + 0.8 * features["punctuation_variety"] - 0.38 * gram_err - 0.25 * slips

    return {
        "task_response": round_ielts_band(tr),
        "coherence_cohesion": round_ielts_band(cc),
        "lexical_resource": round_ielts_band(lr),
        "grammatical_range_accuracy": round_ielts_band(gra),
    }


def heuristic_speaking_scores(features: Dict[str, float]) -> Dict[str, float]:
    """Transparent rule-based baseline for IELTS Speaking (Nigerian accent-fair)."""
    wpm = features["speech_rate_wpm"]
    pause = features["pause_ratio"]
    hes = features["long_hesitation_per_min"]
    run_s = features["mean_speech_run_sec"]
    fillers = features["filler_per_100w"]
    repairs = features["self_repair_per_100w"]
    guiraud = features["guiraud_r"]
    less_common = features["less_common_vocab_ratio"]
    sub = features["subordinator_density"]
    energy_mod = features["energy_modulation"]
    intelligibility = features["asr_intelligibility"]

    pace_penalty = abs(wpm - 140.0) / 70.0
    fc = (
        6.8
        - 1.3 * pace_penalty
        - 3.5 * max(0.0, pause - 0.20)
        - 0.28 * hes
        + 0.30 * min(run_s, 5.0)
        - 0.20 * fillers
        - 0.25 * repairs
    )

    lr = 3.2 + 0.35 * min(guiraud, 10.5) + 10.0 * min(less_common, 0.14) + 0.6 * features["topic_relevance"]
    gra = 4.0 + 0.45 * min(sub, 5.0) + 0.22 * min(guiraud, 10.0) - 0.22 * repairs - 0.12 * fillers

    mod_score = 1.0 - min(1.0, abs(energy_mod - 0.48) / 0.45)
    pron = 2.6 + 4.8 * intelligibility + 1.1 * mod_score - 0.10 * hes

    return {
        "fluency_coherence": round_ielts_band(fc),
        "lexical_resource": round_ielts_band(lr),
        "grammatical_range_accuracy": round_ielts_band(gra),
        "pronunciation": round_ielts_band(pron),
    }


class RubricCalibrator:
    """Multi-output RidgeCV regressor mapping extracted features to 4 IELTS criteria."""

    def __init__(self, module: str, feature_names: Sequence[str], criteria_names: Sequence[str]):
        self.module = module
        self.feature_names = list(feature_names)
        self.criteria_names = list(criteria_names)
        self.pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    MultiOutputRegressor(
                        RidgeCV(alphas=np.logspace(-2, 3, 25))
                    ),
                ),
            ]
        )
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RubricCalibrator":
        self.pipeline.fit(X, y)
        self.is_fitted = True
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Calibrator must be fitted before calling predict_raw.")
        preds = self.pipeline.predict(X)
        return np.clip(preds, 1.0, 9.0)

    def predict_criteria(self, features: Dict[str, float]) -> Dict[str, float]:
        vec = np.array([[float(features[k]) for k in self.feature_names]], dtype=np.float64)
        raw = self.predict_raw(vec)[0]
        return {
            name: round_ielts_band(float(val))
            for name, val in zip(self.criteria_names, raw)
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "RubricCalibrator":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected RubricCalibrator in {path}, got {type(obj)}")
        return obj


class HybridWritingModel:
    """Ensemble combining TF-IDF (word + char n-grams) Ridge + HistGradientBoosting on rubric features.

    Trained on thousands of real graded IELTS Task 2 essays. Fast CPU inference (<10ms per essay).
    """

    def __init__(self, blend_weight_text: float = 0.55):
        self.criteria_names = list(WRITING_CRITERIA)
        self.feature_names = list(WRITING_FEATURE_ORDER)
        self.blend_weight_text = blend_weight_text

        self.word_tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=8000,
            min_df=3,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.char_tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=6000,
            min_df=5,
            sublinear_tf=True,
        )
        self.text_model = MultiOutputRegressor(Ridge(alpha=4.0))
        self.feature_model = MultiOutputRegressor(
            HistGradientBoostingRegressor(
                max_iter=200,
                max_depth=5,
                learning_rate=0.05,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=42,
            )
        )
        self.is_fitted = False

    def fit(self, essays: Sequence[str], X_features: np.ndarray, y_criteria: np.ndarray) -> "HybridWritingModel":
        Xw = self.word_tfidf.fit_transform(essays)
        Xc = self.char_tfidf.fit_transform(essays)
        X_text = hstack([Xw, Xc]).tocsr()

        self.text_model.fit(X_text, y_criteria)
        self.feature_model.fit(X_features, y_criteria)
        self.is_fitted = True
        return self

    def predict_raw(self, essays: Sequence[str], X_features: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("HybridWritingModel must be fitted before prediction.")
        Xw = self.word_tfidf.transform(essays)
        Xc = self.char_tfidf.transform(essays)
        X_text = hstack([Xw, Xc]).tocsr()

        p_text = self.text_model.predict(X_text)
        p_feat = self.feature_model.predict(X_features)
        w = self.blend_weight_text
        blended = w * p_text + (1.0 - w) * p_feat
        return np.clip(blended, 1.0, 9.0)

    def predict_criteria(self, essay: str, features: Dict[str, float]) -> Dict[str, float]:
        X_feat = np.array([[float(features[k]) for k in self.feature_names]], dtype=np.float64)
        raw = self.predict_raw([essay], X_feat)[0]
        return {
            name: round_ielts_band(float(val))
            for name, val in zip(self.criteria_names, raw)
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @classmethod
    def load(cls, path: Path) -> "HybridWritingModel":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected HybridWritingModel in {path}, got {type(obj)}")
        return obj


def make_writing_calibrator() -> RubricCalibrator:
    return RubricCalibrator("writing", WRITING_FEATURE_ORDER, WRITING_CRITERIA)


def make_speaking_calibrator() -> RubricCalibrator:
    return RubricCalibrator("speaking", SPEAKING_FEATURE_ORDER, SPEAKING_CRITERIA)


def vectorize_writing_rows(feature_dicts: List[Dict[str, float]]) -> np.ndarray:
    return np.array([writing_feature_vector(f) for f in feature_dicts], dtype=np.float64)


def vectorize_speaking_rows(feature_dicts: List[Dict[str, float]]) -> np.ndarray:
    return np.array([speaking_feature_vector(f) for f in feature_dicts], dtype=np.float64)
