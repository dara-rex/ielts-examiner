"""End-to-end IELTS Writing & Speaking examiner with Whisper ASR and rubric rewrites."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Literal, Optional, Union

from .asr import WhisperTranscriber
from .calibrator import (
    HybridWritingModel,
    RubricCalibrator,
    heuristic_speaking_scores,
    heuristic_writing_scores,
)
from .features_speaking import analyze_wav_acoustics, extract_speaking_features
from .features_writing import extract_writing_features
from .feedback_llm import generate_rubric_upgrades
from .rubric import (
    DiagnosticIssue,
    ExaminerReport,
    band_descriptor_label,
    compute_overall_band,
    find_academic_register_slips,
)

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


class IELTSExaminer:
    """Rubric-calibrated IELTS Speaking & Writing examiner."""

    def __init__(self, model_dir: Optional[Path] = None, whisper_model: Optional[str] = None):
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self.writing_hybrid = self._try_load_hybrid("writing_hybrid.joblib")
        self.writing_calibrator = self._try_load_calibrator("writing_calibrator.joblib")
        self.speaking_calibrator = self._try_load_calibrator("speaking_calibrator.joblib")
        self.transcriber = WhisperTranscriber(model_size=whisper_model)

    def _try_load_hybrid(self, filename: str) -> Optional[HybridWritingModel]:
        path = self.model_dir / filename
        if path.exists():
            return HybridWritingModel.load(path)
        return None

    def _try_load_calibrator(self, filename: str) -> Optional[RubricCalibrator]:
        path = self.model_dir / filename
        if path.exists():
            return RubricCalibrator.load(path)
        return None

    def score_writing(
        self,
        essay: str,
        prompt: str = "",
        task_type: Literal["task1", "task2"] = "task2",
        use_calibrator: bool = True,
        include_upgrades: bool = True,
    ) -> ExaminerReport:
        features = extract_writing_features(essay, prompt=prompt, task_type=task_type)
        if use_calibrator and self.writing_hybrid is not None:
            criteria = self.writing_hybrid.predict_criteria(essay, features)
            mode = "hybrid_ml_ensemble"
        elif use_calibrator and self.writing_calibrator is not None:
            criteria = self.writing_calibrator.predict_criteria(features)
            mode = "ml_calibrated"
        else:
            criteria = heuristic_writing_scores(features)
            mode = "heuristic_baseline"

        overall = compute_overall_band(list(criteria.values()))
        issues = find_academic_register_slips(essay)
        min_words = 150 if task_type == "task1" else 250

        if features["word_count"] < min_words:
            issues.append(
                DiagnosticIssue(
                    category="task",
                    excerpt=f"{int(features['word_count'])} words",
                    suggestion=f"Write at least {min_words} words",
                    explanation=(
                        f"IELTS {task_type.upper()} expects a minimum of {min_words} words; "
                        "under-length responses cap your Task Response/Achievement band."
                    ),
                )
            )

        if features["paragraph_count"] < 3:
            issues.append(
                DiagnosticIssue(
                    category="coherence",
                    excerpt=f"{int(features['paragraph_count'])} paragraph(s)",
                    suggestion="Use 4 clear paragraphs (Intro, Body 1, Body 2, Conclusion)",
                    explanation="Clear paragraphing with one central idea per body paragraph is required for Band 7+.",
                )
            )

        if features["prompt_relevance"] < 0.35 and prompt.strip():
            issues.append(
                DiagnosticIssue(
                    category="task",
                    excerpt="Low prompt keyword coverage",
                    suggestion="Address every part of the question explicitly",
                    explanation="Ensure your thesis and topic sentences directly answer the prompt rather than using memorized templates.",
                )
            )

        strengths, plan = self._writing_coaching(features, criteria, min_words)
        upgrades = (
            [
                asdict(u)
                for u in generate_rubric_upgrades(
                    text=essay,
                    prompt=prompt,
                    criteria_scores=criteria,
                    overall_band=overall,
                    issues=issues,
                    module="writing",
                )
            ]
            if include_upgrades
            else []
        )

        return ExaminerReport(
            module="writing",
            overall_band=overall,
            descriptor=band_descriptor_label(overall),
            criteria=criteria,
            features=features,
            issues=issues,
            strengths=strengths,
            next_band_plan=plan,
            upgrades=upgrades,
            scorer_mode=mode,
        )

    def score_speaking(
        self,
        transcript: str,
        prompt: str = "",
        duration_sec: Optional[float] = None,
        wav_source: Optional[Union[str, Path, bytes]] = None,
        acoustic_override: Optional[Dict[str, float]] = None,
        asr_word_confidences: Optional[List[float]] = None,
        use_calibrator: bool = True,
        include_upgrades: bool = True,
    ) -> ExaminerReport:
        features = extract_speaking_features(
            transcript=transcript,
            prompt=prompt,
            duration_sec=duration_sec,
            wav_source=wav_source,
            acoustic_override=acoustic_override,
            asr_word_confidences=asr_word_confidences,
        )
        if use_calibrator and self.speaking_calibrator is not None:
            criteria = self.speaking_calibrator.predict_criteria(features)
            mode = "ml_calibrated"
        else:
            criteria = heuristic_speaking_scores(features)
            mode = "heuristic_baseline"

        overall = compute_overall_band(list(criteria.values()))
        issues: List[DiagnosticIssue] = []

        if features["long_hesitation_per_min"] >= 3.0:
            issues.append(
                DiagnosticIssue(
                    category="fluency",
                    excerpt=f"{features['long_hesitation_per_min']:.1f} long pauses/min",
                    suggestion="Bridge ideas with discourse markers while thinking",
                    explanation="Frequent pauses longer than 1 second signal language-search hesitation in IELTS Speaking.",
                )
            )

        if features["filler_per_100w"] >= 3.5:
            issues.append(
                DiagnosticIssue(
                    category="fluency",
                    excerpt=f"{features['filler_per_100w']:.1f} fillers per 100 words",
                    suggestion="Replace 'um/uh/like' with brief silent pauses or signposting ('To be honest,', 'Looking back,')",
                    explanation="Overusing filled pauses reduces Fluency & Coherence below Band 7.",
                )
            )

        if features["speech_rate_wpm"] < 105:
            issues.append(
                DiagnosticIssue(
                    category="fluency",
                    excerpt=f"{features['speech_rate_wpm']:.0f} WPM",
                    suggestion="Aim for a steady 125–155 WPM conversational pace",
                    explanation="Speaking noticeably slowly makes responses feel laboured even when grammar is accurate.",
                )
            )
        elif features["speech_rate_wpm"] > 185:
            issues.append(
                DiagnosticIssue(
                    category="pronunciation",
                    excerpt=f"{features['speech_rate_wpm']:.0f} WPM",
                    suggestion="Slow slightly and stress key content words",
                    explanation="Rushing reduces syllable clarity and natural sentence stress (note: your Nigerian accent itself is never penalized).",
                )
            )

        strengths, plan = self._speaking_coaching(features, criteria)
        upgrades = (
            [
                asdict(u)
                for u in generate_rubric_upgrades(
                    text=transcript,
                    prompt=prompt,
                    criteria_scores=criteria,
                    overall_band=overall,
                    issues=issues,
                    module="speaking",
                )
            ]
            if include_upgrades
            else []
        )

        return ExaminerReport(
            module="speaking",
            overall_band=overall,
            descriptor=band_descriptor_label(overall),
            criteria=criteria,
            features=features,
            issues=issues,
            strengths=strengths,
            next_band_plan=plan,
            upgrades=upgrades,
            transcript=transcript,
            scorer_mode=mode,
        )

    def score_speaking_audio(
        self,
        audio_source: Union[str, Path, bytes],
        prompt: str = "",
        filename: str = "recording.wav",
        use_calibrator: bool = True,
    ) -> ExaminerReport:
        """End-to-end audio-only IELTS Speaking evaluation using Whisper ASR + acoustic DSP."""
        suffix = Path(filename).suffix or ".wav"
        asr_res = self.transcriber.transcribe(audio_source, suffix=suffix)

        # Merge direct WAV RMS acoustics if 16-bit PCM WAV; else use Whisper word-timing acoustics
        acoustics = dict(asr_res.derived_acoustics)
        if suffix.lower() == ".wav":
            try:
                wav_dsp = analyze_wav_acoustics(audio_source)
                acoustics.update(wav_dsp)
                acoustics["asr_intelligibility"] = asr_res.derived_acoustics.get("asr_intelligibility", 0.85)
            except Exception:
                pass

        transcript = asr_res.transcript or "(no speech detected)"
        return self.score_speaking(
            transcript=transcript,
            prompt=prompt,
            duration_sec=asr_res.duration_sec,
            acoustic_override=acoustics,
            asr_word_confidences=asr_res.word_confidences or None,
            use_calibrator=use_calibrator,
        )

    @staticmethod
    def _writing_coaching(
        features: Dict[str, float],
        criteria: Dict[str, float],
        min_words: int,
    ) -> tuple[List[str], List[str]]:
        strengths: List[str] = []
        plan: List[str] = []

        if features["word_count"] >= min_words:
            strengths.append(f"Met target length ({int(features['word_count'])} words).")
        if features["guiraud_r"] >= 8.5 and features["awl_ratio"] >= 0.06:
            strengths.append("Strong lexical range and academic vocabulary usage.")
        if features["subordinator_density"] >= 2.2 and features["sentence_len_std"] >= 5.5:
            strengths.append("Good mix of complex and varied sentence structures.")
        if features["register_slip_rate"] == 0.0:
            strengths.append("Clean formal academic register (British/Nigerian spelling fully accepted).")

        weakest = sorted(criteria.items(), key=lambda kv: kv[1])[:2]
        for crit, score in weakest:
            if crit == "task_response":
                plan.append(
                    f"Lift Task Response (currently {score}): state a clear position in the intro and develop each body paragraph with a concrete real-world example."
                )
            elif crit == "coherence_cohesion":
                plan.append(
                    f"Lift Coherence & Cohesion (currently {score}): replace mechanical openers ('Firstly/Secondly') with referencing ('This trend...', 'Such policies...')."
                )
            elif crit == "lexical_resource":
                plan.append(
                    f"Lift Lexical Resource (currently {score}): reduce word repetition and swap vague phrases for precise collocations (e.g., 'alleviate congestion', 'viable alternative')."
                )
            elif crit == "grammatical_range_accuracy":
                plan.append(
                    f"Lift Grammatical Range & Accuracy (currently {score}): proofread subject-verb agreement and add at least 2–3 concessive/relative clauses ('Although...', 'which...')."
                )

        if not strengths:
            strengths.append("Clear attempt to engage with the topic.")
        return strengths, plan

    @staticmethod
    def _speaking_coaching(
        features: Dict[str, float],
        criteria: Dict[str, float],
    ) -> tuple[List[str], List[str]]:
        strengths: List[str] = []
        plan: List[str] = []

        if 120 <= features["speech_rate_wpm"] <= 165 and features["long_hesitation_per_min"] < 2.0:
            strengths.append(f"Natural conversational pace ({features['speech_rate_wpm']:.0f} WPM) with minimal long hesitations.")
        if features["filler_per_100w"] < 2.0:
            strengths.append("Low filler-word usage, keeping speech crisp and confident.")
        if features["guiraud_r"] >= 7.5:
            strengths.append("Good spoken vocabulary range without awkward repetition.")
        if features["asr_intelligibility"] >= 0.85:
            strengths.append("High overall intelligibility (remember: IELTS rewards clarity, not a British/American accent).")

        weakest = sorted(criteria.items(), key=lambda kv: kv[1])[:2]
        for crit, score in weakest:
            if crit == "fluency_coherence":
                plan.append(
                    f"Lift Fluency & Coherence (currently {score}): practice 2-minute Part 2 cue cards using a 4-point structure (Context -> Story -> Feeling -> Reflection) to cut mid-sentence pauses."
                )
            elif crit == "lexical_resource":
                plan.append(
                    f"Lift Lexical Resource (currently {score}): build 10–15 natural idiomatic collocations you actually use comfortably instead of repeating basic adjectives ('good/bad/nice')."
                )
            elif crit == "grammatical_range_accuracy":
                plan.append(
                    f"Lift Grammatical Range (currently {score}): deliberately shift tenses in Part 2/3 (past anecdote -> present comparison -> hypothetical 'if I were to...')."
                )
            elif crit == "pronunciation":
                plan.append(
                    f"Lift Pronunciation (currently {score}): focus on sentence stress and rising/falling intonation on key words—keep your natural Nigerian accent clear and well-paced."
                )

        if not strengths:
            strengths.append("Completed spoken response with clear structure to build on.")
        return strengths, plan
