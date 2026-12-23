"""Whisper ASR wrapper with word-level timestamps and Nigerian-accent-fair intelligibility.

Uses `faster-whisper` (CTranslate2) on CPU when installed. Produces:
  - transcript
  - word-level timestamps & confidences
  - inter-word hesitation & speech-rate acoustics (works on WAV, WebM, MP3, OGG, M4A)
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np


@dataclass
class WordTiming:
    word: str
    start: float
    end: float
    probability: float


@dataclass
class TranscriptionResult:
    transcript: str
    language: str
    duration_sec: float
    words: List[WordTiming] = field(default_factory=list)
    word_confidences: List[float] = field(default_factory=list)
    derived_acoustics: Dict[str, float] = field(default_factory=dict)


class WhisperTranscriber:
    """Lazy-loading faster-whisper transcriber with accent-fair confidence aggregation."""

    def __init__(
        self,
        model_size: Optional[str] = None,
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        self.model_size = model_size or os.getenv("IELTS_WHISPER_MODEL", "tiny.en")
        self.device = device
        self.compute_type = compute_type
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe(
        self,
        audio_source: Union[str, Path, bytes],
        suffix: str = ".wav",
    ) -> TranscriptionResult:
        """Transcribe an audio file path or raw bytes (WAV, WebM, MP3, OGG)."""
        model = self._ensure_model()

        temp_path: Optional[Path] = None
        try:
            if isinstance(audio_source, bytes):
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                    tf.write(audio_source)
                    temp_path = Path(tf.name)
                target = str(temp_path)
            else:
                target = str(audio_source)

            segments_gen, info = model.transcribe(
                target,
                language="en",
                word_timestamps=True,
                vad_filter=True,
                beam_size=1,
            )

            text_parts: List[str] = []
            words: List[WordTiming] = []
            for seg in segments_gen:
                text_parts.append(seg.text.strip())
                if getattr(seg, "words", None):
                    for w in seg.words:
                        words.append(
                            WordTiming(
                                word=w.word.strip(),
                                start=float(w.start),
                                end=float(w.end),
                                probability=float(w.probability),
                            )
                        )

            transcript = " ".join(p for p in text_parts if p).strip()
            duration = float(getattr(info, "duration", 0.0) or 0.0)
            if duration <= 0.0 and words:
                duration = max(1.0, words[-1].end)

            derived = derive_acoustics_from_word_timings(words, duration)
            confs = [w.probability for w in words]

            return TranscriptionResult(
                transcript=transcript,
                language=str(getattr(info, "language", "en")),
                duration_sec=round(duration, 3),
                words=words,
                word_confidences=confs,
                derived_acoustics=derived,
            )
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)


def derive_acoustics_from_word_timings(
    words: List[WordTiming],
    duration_sec: float,
) -> Dict[str, float]:
    """Compute pause ratio, hesitations/min, and accent-fair intelligibility from word timings.

    Uses a 15% lower-trimmed mean of word confidences so legitimate Nigerian proper nouns
    (e.g., Lagos, Abuja, JAMB, NYSC, jollof) do not unfairly drag down pronunciation scores.
    """
    dur = max(float(duration_sec), 1.0)
    if not words:
        return {
            "duration_sec": round(dur, 3),
            "voiced_sec": 0.0,
            "pause_ratio": 1.0,
            "long_hesitation_per_min": 0.0,
            "mean_speech_run_sec": 0.0,
            "energy_modulation": 0.42,
            "asr_intelligibility": 0.5,
        }

    voiced_sec = sum(max(0.02, w.end - w.start) for w in words)
    voiced_sec = min(voiced_sec, dur)
    pause_ratio = max(0.0, min(1.0, 1.0 - (voiced_sec / dur)))

    gaps: List[float] = []
    speech_runs: List[float] = []
    run_start = words[0].start
    prev_end = words[0].end
    for w in words[1:]:
        gap = max(0.0, w.start - prev_end)
        if gap >= 0.35:
            gaps.append(gap)
            speech_runs.append(max(0.1, prev_end - run_start))
            run_start = w.start
        prev_end = max(prev_end, w.end)
    speech_runs.append(max(0.1, prev_end - run_start))

    long_hesitations = sum(1 for g in gaps if g >= 1.0)
    long_hes_per_min = (long_hesitations / dur) * 60.0
    mean_run = float(np.mean(speech_runs)) if speech_runs else 0.0

    # Accent-fair intelligibility: drop the bottom 15% outlier words (proper nouns / local terms)
    probs = sorted(w.probability for w in words)
    trim = int(len(probs) * 0.15)
    core_probs = probs[trim:] if len(probs) > 5 else probs
    intelligibility = float(np.clip(np.mean(core_probs), 0.0, 1.0))

    return {
        "duration_sec": round(dur, 3),
        "voiced_sec": round(voiced_sec, 3),
        "pause_ratio": round(pause_ratio, 4),
        "long_hesitation_per_min": round(long_hes_per_min, 3),
        "mean_speech_run_sec": round(mean_run, 3),
        "energy_modulation": 0.44,
        "asr_intelligibility": round(intelligibility, 4),
    }
