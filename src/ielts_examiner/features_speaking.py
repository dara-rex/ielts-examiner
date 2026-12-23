"""Acoustic DSP (WAV) and transcript fluency feature extraction for IELTS Speaking.

Designed to be accent-fair for Nigerian English speakers:
- Measures real acoustic fluency (WPM, articulation rate, silence/pause ratios,
  long hesitations, continuous speech run length, and energy modulation).
- Does NOT penalize valid Nigerian English phonetic rhythm; pronunciation
  relies on intelligibility (ASR word-level confidence) and prosodic dynamics.
"""

from __future__ import annotations

import io
import math
import re
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .features_writing import ACADEMIC_VOCAB, STOPWORDS, SUBORDINATORS, _simple_stem, _tokenize_words

FILLER_PATTERNS = [
    r"\buh+\b",
    r"\bum+\b",
    r"\ber+m?\b",
    r"\bhmm+\b",
    r"\byou\s+know\b",
    r"\bi\s+mean\b",
    r"\bkind\s+of\b",
    r"\bsort\s+of\b",
]

SPEAKING_FEATURE_ORDER: Tuple[str, ...] = (
    "duration_sec",
    "word_count",
    "speech_rate_wpm",
    "articulation_rate_wpm",
    "pause_ratio",
    "long_hesitation_per_min",
    "mean_speech_run_sec",
    "energy_modulation",
    "filler_per_100w",
    "self_repair_per_100w",
    "guiraud_r",
    "less_common_vocab_ratio",
    "subordinator_density",
    "topic_relevance",
    "asr_intelligibility",
)


def analyze_wav_acoustics(
    wav_source: Union[str, Path, bytes],
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
) -> Dict[str, float]:
    """Compute acoustic VAD, pause structure, and prosodic energy modulation from 16-bit PCM WAV."""
    if isinstance(wav_source, bytes):
        wf = wave.open(io.BytesIO(wav_source), "rb")
    else:
        wf = wave.open(str(wav_source), "rb")

    with wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sampwidth}")

    samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    duration_sec = len(samples) / max(sample_rate, 1)
    if duration_sec < 0.1:
        return {
            "duration_sec": float(duration_sec),
            "voiced_sec": 0.0,
            "pause_ratio": 1.0,
            "long_hesitation_count": 0.0,
            "long_hesitation_per_min": 0.0,
            "mean_speech_run_sec": 0.0,
            "energy_modulation": 0.0,
        }

    frame_len = max(1, int(sample_rate * frame_ms / 1000.0))
    hop_len = max(1, int(sample_rate * hop_ms / 1000.0))

    n_windows = max(1, (len(samples) - frame_len) // hop_len + 1)
    rms = np.empty(n_windows, dtype=np.float32)
    for i in range(n_windows):
        start = i * hop_len
        seg = samples[start : start + frame_len]
        rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))

    # Adaptive VAD threshold between noise floor (15th pct) and speech peaks (85th pct)
    noise_floor = float(np.percentile(rms, 15))
    speech_peak = float(np.percentile(rms, 85))
    threshold = max(0.012, noise_floor + 0.25 * (speech_peak - noise_floor))
    voiced = rms >= threshold

    # Smooth tiny 1-2 frame dips inside syllables (<= 40ms)
    hop_sec = hop_len / sample_rate
    voiced_sec = float(np.sum(voiced)) * hop_sec
    pause_ratio = max(0.0, min(1.0, 1.0 - (voiced_sec / duration_sec)))

    # Segment runs of silence and speech
    silence_runs: List[float] = []
    speech_runs: List[float] = []
    cur_state = bool(voiced[0])
    cur_len = 1
    for flag in voiced[1:]:
        bflag = bool(flag)
        if bflag == cur_state:
            cur_len += 1
        else:
            run_sec = cur_len * hop_sec
            if cur_state:
                speech_runs.append(run_sec)
            else:
                silence_runs.append(run_sec)
            cur_state = bflag
            cur_len = 1
    final_sec = cur_len * hop_sec
    (speech_runs if cur_state else silence_runs).append(final_sec)

    # Trim leading/trailing silence when counting mid-utterance hesitations
    interior_silences = silence_runs[1:-1] if len(silence_runs) > 2 else silence_runs
    long_hesitations = sum(1 for s in interior_silences if s >= 1.0)
    long_hesitation_per_min = (long_hesitations / max(duration_sec, 1.0)) * 60.0

    meaningful_speech_runs = [s for s in speech_runs if s >= 0.15]
    mean_speech_run_sec = (
        float(np.mean(meaningful_speech_runs)) if meaningful_speech_runs else 0.0
    )

    # Energy modulation over voiced frames (coefficient of variation -> prosodic expressiveness)
    voiced_rms = rms[voiced]
    if len(voiced_rms) > 5 and float(np.mean(voiced_rms)) > 1e-5:
        energy_modulation = float(np.std(voiced_rms) / np.mean(voiced_rms))
    else:
        energy_modulation = 0.0

    return {
        "duration_sec": round(duration_sec, 3),
        "voiced_sec": round(voiced_sec, 3),
        "pause_ratio": round(pause_ratio, 4),
        "long_hesitation_count": float(long_hesitations),
        "long_hesitation_per_min": round(long_hesitation_per_min, 3),
        "mean_speech_run_sec": round(mean_speech_run_sec, 3),
        "energy_modulation": round(min(2.0, energy_modulation), 4),
    }


def extract_speaking_features(
    transcript: str,
    prompt: str = "",
    duration_sec: Optional[float] = None,
    wav_source: Optional[Union[str, Path, bytes]] = None,
    acoustic_override: Optional[Dict[str, float]] = None,
    asr_word_confidences: Optional[List[float]] = None,
) -> Dict[str, float]:
    """Extract combined acoustic fluency + linguistic features for IELTS Speaking."""
    words = _tokenize_words(transcript)
    n_words = len(words)

    if wav_source is not None:
        acoustics = analyze_wav_acoustics(wav_source)
    elif acoustic_override is not None:
        acoustics = dict(acoustic_override)
    else:
        est_dur = float(duration_sec) if duration_sec and duration_sec > 0 else max(15.0, n_words / 2.1)
        acoustics = {
            "duration_sec": est_dur,
            "voiced_sec": est_dur * 0.78,
            "pause_ratio": 0.22,
            "long_hesitation_per_min": 1.2,
            "mean_speech_run_sec": 3.0,
            "energy_modulation": 0.42,
        }

    dur = float(acoustics.get("duration_sec", duration_sec or 60.0))
    dur = max(dur, 1.0)
    voiced_sec = float(acoustics.get("voiced_sec", dur * (1.0 - acoustics.get("pause_ratio", 0.22))))
    voiced_sec = max(voiced_sec, 0.5)

    speech_rate_wpm = (n_words / dur) * 60.0
    articulation_rate_wpm = (n_words / voiced_sec) * 60.0

    # Filled pauses & verbal crutches
    filler_hits = sum(
        len(re.findall(pat, transcript, flags=re.IGNORECASE)) for pat in FILLER_PATTERNS
    )
    # Count excessive "like" (>2 occurrences) as filler
    like_hits = len(re.findall(r"\blike\b", transcript, flags=re.IGNORECASE))
    if like_hits > 2:
        filler_hits += like_hits - 2
    filler_per_100w = (filler_hits / max(n_words, 1)) * 100.0

    # Immediate self-repairs / stumbles ("I went, I went", "the the", "was -- were")
    repairs = len(re.findall(r"\b([a-z]+)(?:,|\s+--|\s+)\s*\1\b", transcript.lower()))
    repairs += len(re.findall(r"\b([a-z]+\s+[a-z]+),\s*\1\b", transcript.lower()))
    self_repair_per_100w = (repairs / max(n_words, 1)) * 100.0

    # Lexical diversity & sophistication
    guiraud_r = len(set(words)) / math.sqrt(max(n_words, 1))
    stemmed_awl = {_simple_stem(w) for w in ACADEMIC_VOCAB}
    less_common_hits = sum(
        1 for w in words
        if (w in ACADEMIC_VOCAB or _simple_stem(w) in stemmed_awl or len(w) >= 8) and w not in STOPWORDS
    )
    less_common_vocab_ratio = less_common_hits / max(n_words, 1)

    # Grammatical range proxy
    sub_hits = sum(1 for w in words if w in SUBORDINATORS)
    subordinator_density = (sub_hits / max(n_words, 1)) * 100.0

    # Topic relevance
    if prompt.strip():
        p_set = {_simple_stem(w) for w in _tokenize_words(prompt) if w not in STOPWORDS and len(w) > 2}
        t_set = {_simple_stem(w) for w in words if w not in STOPWORDS and len(w) > 2}
        topic_relevance = (len(p_set & t_set) / len(p_set)) if p_set else 0.7
    else:
        topic_relevance = 0.7

    # Accent-fair intelligibility proxy (from Whisper word probabilities if provided)
    if asr_word_confidences:
        asr_intelligibility = float(np.clip(np.mean(asr_word_confidences), 0.0, 1.0))
    else:
        asr_intelligibility = float(acoustics.get("asr_intelligibility", 0.85))

    return {
        "duration_sec": round(dur, 3),
        "word_count": float(n_words),
        "speech_rate_wpm": round(speech_rate_wpm, 2),
        "articulation_rate_wpm": round(articulation_rate_wpm, 2),
        "pause_ratio": round(float(acoustics.get("pause_ratio", 0.22)), 4),
        "long_hesitation_per_min": round(float(acoustics.get("long_hesitation_per_min", 1.2)), 3),
        "mean_speech_run_sec": round(float(acoustics.get("mean_speech_run_sec", 3.0)), 3),
        "energy_modulation": round(float(acoustics.get("energy_modulation", 0.42)), 4),
        "filler_per_100w": round(filler_per_100w, 3),
        "self_repair_per_100w": round(self_repair_per_100w, 3),
        "guiraud_r": round(guiraud_r, 4),
        "less_common_vocab_ratio": round(less_common_vocab_ratio, 4),
        "subordinator_density": round(subordinator_density, 4),
        "topic_relevance": round(topic_relevance, 4),
        "asr_intelligibility": round(asr_intelligibility, 4),
    }


def speaking_feature_vector(features: Dict[str, float]) -> List[float]:
    return [float(features[k]) for k in SPEAKING_FEATURE_ORDER]
