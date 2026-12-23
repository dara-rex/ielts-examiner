"""FastAPI service for the NaijaBand IELTS Speaking & Writing Examiner."""

from __future__ import annotations

from dataclasses import asdict
from typing import Dict, List, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .examiner import IELTSExaminer

app = FastAPI(
    title="NaijaBand IELTS Examiner API",
    version="0.1.0",
    description="Rubric-calibrated IELTS Speaking & Writing ML Examiner tuned for Nigerian candidates.",
)

examiner = IELTSExaminer()

SAMPLE_PROMPTS = {
    "writing_task2": [
        {
            "id": "wt2-remote-work",
            "prompt": (
                "Many companies now allow employees to work remotely full-time. "
                "Do the advantages of remote work outweigh the disadvantages?"
            ),
        },
        {
            "id": "wt2-urban-transport",
            "prompt": (
                "Traffic congestion in major cities continues to worsen despite road expansion. "
                "What are the main causes of this problem, and what measures can governments take to solve it?"
            ),
        },
        {
            "id": "wt2-brain-drain",
            "prompt": (
                "An increasing number of skilled professionals are emigrating from developing countries "
                "to wealthier nations. What are the effects of this trend on their home countries, "
                "and how can governments encourage talent to stay?"
            ),
        },
    ],
    "speaking_part2": [
        {
            "id": "sp2-skill-learned",
            "prompt": (
                "Describe a practical skill you learned outside of school. "
                "You should say: what the skill is, how you learned it, why it was challenging, "
                "and explain how this skill has helped you."
            ),
        },
        {
            "id": "sp2-tech-problem",
            "prompt": (
                "Describe a time when a piece of technology helped you solve an important problem. "
                "You should say: what the problem was, what technology you used, how it helped, "
                "and explain how you felt about the outcome."
            ),
        },
    ],
}


class WritingScoreRequest(BaseModel):
    prompt: str = Field(default="", description="IELTS Writing Task 1 or Task 2 prompt")
    essay: str = Field(..., min_length=20, description="Candidate essay text")
    task_type: Literal["task1", "task2"] = "task2"
    use_calibrator: bool = True


class SpeakingScoreRequest(BaseModel):
    prompt: str = Field(default="", description="IELTS Speaking cue card or question")
    transcript: str = Field(..., min_length=10, description="Spoken response transcript")
    duration_sec: Optional[float] = Field(default=None, gt=0)
    asr_word_confidences: Optional[List[float]] = None
    acoustic_override: Optional[Dict[str, float]] = None
    use_calibrator: bool = True


@app.get("/health")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "writing_calibrator_loaded": examiner.writing_calibrator is not None,
        "speaking_calibrator_loaded": examiner.speaking_calibrator is not None,
    }


@app.get("/v1/prompts")
def list_prompts() -> Dict[str, object]:
    return SAMPLE_PROMPTS


@app.post("/v1/writing/score")
def score_writing(req: WritingScoreRequest) -> Dict[str, object]:
    report = examiner.score_writing(
        essay=req.essay,
        prompt=req.prompt,
        task_type=req.task_type,
        use_calibrator=req.use_calibrator,
    )
    return asdict(report)


@app.post("/v1/speaking/score")
def score_speaking(req: SpeakingScoreRequest) -> Dict[str, object]:
    report = examiner.score_speaking(
        transcript=req.transcript,
        prompt=req.prompt,
        duration_sec=req.duration_sec,
        acoustic_override=req.acoustic_override,
        asr_word_confidences=req.asr_word_confidences,
        use_calibrator=req.use_calibrator,
    )
    return asdict(report)


@app.post("/v1/speaking/score-wav")
async def score_speaking_wav(
    transcript: str = Form(...),
    prompt: str = Form(""),
    audio: UploadFile = File(...),
) -> Dict[str, object]:
    wav_bytes = await audio.read()
    try:
        report = examiner.score_speaking(
            transcript=transcript,
            prompt=prompt,
            wav_source=wav_bytes,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid 16-bit PCM WAV file: {exc}") from exc
    return asdict(report)
