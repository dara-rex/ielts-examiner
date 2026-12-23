"""Unit and integration tests for the NaijaBand IELTS Examiner."""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest

from ielts_examiner.examiner import IELTSExaminer
from ielts_examiner.features_speaking import analyze_wav_acoustics
from ielts_examiner.features_writing import extract_writing_features
from ielts_examiner.rubric import (
    compute_overall_band,
    find_academic_register_slips,
    round_ielts_band,
)


def _make_synthetic_wav(segments: list[tuple[float, float]], sample_rate: int = 16000) -> bytes:
    """Create a 16-bit PCM WAV from (duration_sec, amplitude) segments."""
    chunks = []
    for dur, amp in segments:
        n = int(sample_rate * dur)
        t = np.arange(n, dtype=np.float32) / sample_rate
        if amp > 0:
            # Modulated voice-like harmonics
            sig = amp * (0.65 * np.sin(2 * np.pi * 180 * t) + 0.35 * np.sin(2 * np.pi * 420 * t))
        else:
            sig = np.zeros(n, dtype=np.float32)
        chunks.append(sig)
    audio = np.concatenate(chunks)
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_official_ielts_rounding():
    assert round_ielts_band(6.125) == 6.0
    assert round_ielts_band(6.25) == 6.5
    assert round_ielts_band(6.625) == 6.5
    assert round_ielts_band(6.75) == 7.0
    assert round_ielts_band(8.875) == 9.0
    assert compute_overall_band([6.5, 6.5, 6.0, 6.0]) == 6.5
    assert compute_overall_band([7.0, 7.0, 6.5, 6.5]) == 7.0


def test_commonwealth_spelling_not_penalized_and_register_slips_caught():
    clean_ng_academic = (
        "Organisations in major urban centres should prioritise sustainable programmes "
        "to analyse behaviour and modernise transport infrastructure."
    )
    assert find_academic_register_slips(clean_ng_academic) == []

    slipped = (
        "This essay will discuss about why schools comprise of bad equipments "
        "and how students can be able to return back on the long run."
    )
    slips = find_academic_register_slips(slipped)
    found = {s.excerpt.lower() for s in slips}
    assert "discuss about" in found
    assert "comprise of" in found
    assert "equipments" in found
    assert "can be able to" in found
    assert "return back" in found
    assert "on the long run" in found


def test_wav_acoustic_vad_detects_speech_and_long_hesitations():
    # 2s speech, 1.5s hesitation, 2.5s speech, 1.3s hesitation, 2s speech = 9.3s total
    wav_bytes = _make_synthetic_wav([
        (2.0, 0.35),
        (1.5, 0.0),
        (2.5, 0.45),
        (1.3, 0.0),
        (2.0, 0.30),
    ])
    acoustics = analyze_wav_acoustics(wav_bytes)
    assert 9.2 <= acoustics["duration_sec"] <= 9.4
    assert acoustics["long_hesitation_count"] == 2.0
    assert 0.25 <= acoustics["pause_ratio"] <= 0.38
    assert acoustics["mean_speech_run_sec"] > 1.8


def test_writing_examiner_ranks_strong_essay_above_weak_essay():
    examiner = IELTSExaminer()
    prompt = "Many companies allow employees to work remotely full-time. Do the advantages outweigh the disadvantages?"
    weak = (
        "remote work is good for people today. people stay home and do job without going to office. "
        "i think this is good because traffic is bad and people is always late. in conclusion remote work is good."
    )
    strong = (
        "The widespread adoption of full-time remote work has reshaped modern employment. "
        "Although working exclusively from home can weaken informal mentorship, I contend that its "
        "economic and wellbeing advantages clearly outweigh these drawbacks.\n\n"
        "Primarily, eliminating daily commutes in congested metropolitan centres reclaims hours of "
        "productive time while lowering transport costs. Furthermore, organisations can recruit "
        "specialised talent beyond local boundaries and reduce fixed office expenditure.\n\n"
        "Admittedly, poorly managed remote teams risk isolation and blurred work-life boundaries. "
        "Nevertheless, companies that invest in structured onboarding, clear asynchronous documentation, "
        "and periodic in-person workshops consistently preserve team cohesion.\n\n"
        "In conclusion, because the structural benefits of flexibility and cost efficiency are enduring "
        "whereas collaboration challenges are manageable, remote work represents a net positive shift."
    )
    r_weak = examiner.score_writing(weak, prompt=prompt)
    r_strong = examiner.score_writing(strong, prompt=prompt)
    assert r_strong.overall_band >= r_weak.overall_band + 2.0
    assert any(i.category == "task" for i in r_weak.issues)


def test_speaking_examiner_with_real_wav():
    examiner = IELTSExaminer()
    fluent_wav = _make_synthetic_wav([(4.0, 0.40), (0.3, 0.0), (5.0, 0.45), (0.25, 0.0), (4.5, 0.38)])
    transcript = (
        "One practical skill I taught myself outside school is Python data analysis. "
        "Although debugging messy spreadsheets was initially challenging, consistent daily practice "
        "eventually helped me build forecasting dashboards and win my first analytics contract."
    )
    report = examiner.score_speaking(
        transcript=transcript,
        prompt="Describe a practical skill you learned outside of school.",
        wav_source=fluent_wav,
    )
    assert 5.5 <= report.overall_band <= 9.0
    assert report.features["long_hesitation_per_min"] == 0.0
    assert len(report.next_band_plan) == 2


def test_writing_feature_extraction_sanity():
    f = extract_writing_features("Governments must invest in renewable energy. This reduces emissions.", prompt="renewable energy emissions")
    assert f["word_count"] == 9.0
    assert f["prompt_relevance"] > 0.8


def test_fastapi_endpoints():
    from fastapi.testclient import TestClient
    from ielts_examiner.api import app

    client = TestClient(app)
    res_index = client.get("/")
    assert res_index.status_code == 200
    assert "NaijaBand" in res_index.text

    res_health = client.get("/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "ok"

    res_w = client.post(
        "/v1/writing/score",
        json={
            "prompt": "Do the advantages of remote work outweigh the disadvantages?",
            "essay": (
                "Remote work has transformed employment worldwide. Although some organisations worry about "
                "reduced mentorship, eliminating daily commutes saves hours and lowers operating costs.\n\n"
                "Furthermore, companies can recruit specialised talent globally while employees achieve "
                "better wellbeing. Consequently, with structured management, the advantages clearly outweigh the drawbacks."
            ),
            "task_type": "task2",
        },
    )
    assert res_w.status_code == 200
    body_w = res_w.json()
    assert 1.0 <= body_w["overall_band"] <= 9.0
    assert set(body_w["criteria"].keys()) == {
        "task_response",
        "coherence_cohesion",
        "lexical_resource",
        "grammatical_range_accuracy",
    }

    wav_bytes = _make_synthetic_wav([(3.0, 0.4), (0.3, 0.0), (3.5, 0.42)])
    res_s = client.post(
        "/v1/speaking/score-wav",
        data={
            "prompt": "Describe a skill you learned outside school.",
            "transcript": "I taught myself Python data analysis during the lockdown by practising daily on real datasets.",
        },
        files={"audio": ("sample.wav", wav_bytes, "audio/wav")},
    )
    assert res_s.status_code == 200
    body_s = res_s.json()
    assert 1.0 <= body_s["overall_band"] <= 9.0
    assert body_s["features"]["duration_sec"] > 6.0


def test_asr_word_timing_acoustics_accent_fair():
    from ielts_examiner.asr import WordTiming, derive_acoustics_from_word_timings

    # Simulate Nigerian proper nouns ("Lagos", "jollof") getting lower Whisper probs
    # while core English words have high intelligibility + one 1.3s hesitation.
    words = [
        WordTiming("In", 0.0, 0.2, 0.95),
        WordTiming("Lagos", 0.22, 0.55, 0.42),
        WordTiming("many", 0.58, 0.85, 0.94),
        WordTiming("people", 0.88, 1.2, 0.93),
        WordTiming("love", 2.5, 2.8, 0.96),  # 1.3s hesitation before "love"
        WordTiming("jollof", 2.85, 3.2, 0.38),
        WordTiming("rice", 3.25, 3.6, 0.92),
        WordTiming("every", 3.65, 3.95, 0.94),
        WordTiming("weekend", 4.0, 4.4, 0.95),
    ]
    ac = derive_acoustics_from_word_timings(words, duration_sec=5.0)
    assert ac["long_hesitation_per_min"] >= 10.0
    # Trimmed mean keeps intelligibility high despite low probs on local proper nouns
    assert ac["asr_intelligibility"] > 0.82


def test_offline_rubric_sentence_upgrades():
    from ielts_examiner.feedback_llm import generate_offline_upgrades
    from ielts_examiner.rubric import find_academic_register_slips

    essay = (
        "This essay will discuss about why schools comprise of bad equipments. "
        "There are a lot of big problems that students face every day."
    )
    slips = find_academic_register_slips(essay)
    upgrades = generate_offline_upgrades(essay, slips, module="writing")
    assert len(upgrades) >= 2
    assert "discuss about" not in upgrades[0].upgraded.lower()
    assert "a lot of" not in upgrades[1].upgraded.lower()


