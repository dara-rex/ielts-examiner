"""Official IELTS rubric rules, band rounding, and Nigerian-English register guards."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Sequence

WRITING_CRITERIA = (
    "task_response",
    "coherence_cohesion",
    "lexical_resource",
    "grammatical_range_accuracy",
)

SPEAKING_CRITERIA = (
    "fluency_coherence",
    "lexical_resource",
    "grammatical_range_accuracy",
    "pronunciation",
)

# Valid British / Commonwealth spellings commonly used in Nigeria.
# IELTS explicitly accepts both British and American English as long as consistent.
COMMONWEALTH_VALID_WORDS = {
    "colour", "colours", "colourful", "favour", "favours", "favourable",
    "behaviour", "behaviours", "labour", "neighbour", "neighbours",
    "organisation", "organisations", "organise", "organised", "organising",
    "programme", "programmes", "centre", "centres", "metre", "metres",
    "defence", "offence", "licence", "practise", "travelled", "travelling",
    "analyse", "analysed", "analysing", "prioritise", "recognise", "realise",
    "specialise", "modernise", "urbanisation", "globalisation", "fulfil",
    "enrol", "enrolment", "judgement", "acknowledgement", "catalogue",
}

# Common academic-register / collocation slips seen in Nigerian IELTS essays.
# Each tuple: (regex_pattern, matched_label, academic_suggestion, explanation)
ACADEMIC_REGISTER_SLIPS: List[tuple[str, str, str, str]] = [
    (
        r"\bdiscuss\s+about\b",
        "discuss about",
        "discuss",
        "'Discuss' is transitive and does not take 'about' in standard academic English.",
    ),
    (
        r"\bcomprise\s+of\b",
        "comprise of",
        "comprise / consist of",
        "Use 'comprise' without 'of', or replace with 'consist of'.",
    ),
    (
        r"\bcan\s+be\s+able\s+to\b",
        "can be able to",
        "can / will be able to",
        "Redundant modal construction; use either 'can' or 'be able to'.",
    ),
    (
        r"\breturn\s+back\b",
        "return back",
        "return",
        "Redundant phrasing; 'return' already means 'go/come back'.",
    ),
    (
        r"\bon\s+the\s+long\s+run\b",
        "on the long run",
        "in the long run",
        "Standard academic idiom uses the preposition 'in' ('in the long run').",
    ),
    (
        r"\bin\s+regards\s+to\b",
        "in regards to",
        "with regard to / regarding",
        "Use 'with regard to', 'in regard to', or 'regarding'.",
    ),
    (
        r"\beach\s+and\s+every\b",
        "each and every",
        "each / every",
        "Overly emphatic/informal for IELTS Academic Writing.",
    ),
    (
        r"\binformations\b",
        "informations",
        "information",
        "'Information' is uncountable in English (use 'pieces of information').",
    ),
    (
        r"\bequipments\b",
        "equipments",
        "equipment",
        "'Equipment' is uncountable in English (use 'items of equipment').",
    ),
    (
        r"\badvices\b",
        "advices",
        "advice",
        "'Advice' is uncountable in English (use 'pieces of advice').",
    ),
    (
        r"\bstaffs\b",
        "staffs",
        "staff / staff members",
        "Use 'staff' collectively or 'staff members' for individuals.",
    ),
    (
        r"\bmore\s+also\b",
        "more also",
        "moreover / furthermore",
        "Use 'moreover' or 'furthermore' to introduce an additional point.",
    ),
    (
        r"\bfor\s+instance,\s+like\b",
        "for instance, like",
        "for instance,",
        "Avoid stacking two exemplification markers together.",
    ),
    (
        r"\bput\s+into\s+consideration\b",
        "put into consideration",
        "take into consideration",
        "Standard collocation is 'take into consideration' or 'consider'.",
    ),
    (
        r"\b(?:gonna|wanna|gotta|kinda|sorta|a\s+lot\s+of\s+stuffs|stuffs)\b",
        "informal slang/contraction",
        "formal academic equivalent",
        "Avoid informal spoken forms or 'stuffs' in IELTS Academic Writing.",
    ),
]


def round_ielts_band(score: float) -> float:
    """Round a raw score to the nearest official IELTS half-band in [1.0, 9.0].

    Official IELTS rounding rule:
      - .00 to .24 -> .0
      - .25 to .74 -> .5
      - .75 to .99 -> next whole band
    """
    clamped = max(1.0, min(9.0, float(score)))
    return math.floor(clamped * 2.0 + 0.5) / 2.0


def compute_overall_band(criterion_scores: Sequence[float]) -> float:
    """Compute official IELTS overall band from four criterion scores."""
    if len(criterion_scores) == 0:
        raise ValueError("criterion_scores must be non-empty")
    avg = sum(criterion_scores) / len(criterion_scores)
    return round_ielts_band(avg)


def band_descriptor_label(band: float) -> str:
    """Return the official IELTS user-level descriptor for a band score."""
    b = round_ielts_band(band)
    if b >= 8.5:
        return "Expert / Very Good User"
    if b >= 7.5:
        return "Very Good User"
    if b >= 7.0:
        return "Good User"
    if b >= 6.0:
        return "Competent User"
    if b >= 5.0:
        return "Modest User"
    if b >= 4.0:
        return "Limited User"
    return "Extremely Limited / Intermittent User"


@dataclass
class DiagnosticIssue:
    category: Literal["register", "grammar", "task", "coherence", "fluency", "pronunciation"]
    excerpt: str
    suggestion: str
    explanation: str


@dataclass
class ExaminerReport:
    module: Literal["writing", "speaking"]
    overall_band: float
    descriptor: str
    criteria: Dict[str, float]
    features: Dict[str, float]
    issues: List[DiagnosticIssue] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    next_band_plan: List[str] = field(default_factory=list)
    upgrades: List[Dict[str, str]] = field(default_factory=list)
    transcript: Optional[str] = None
    scorer_mode: str = "heuristic"


def find_academic_register_slips(text: str) -> List[DiagnosticIssue]:
    """Detect common register/collocation issues without penalizing Commonwealth spelling."""
    issues: List[DiagnosticIssue] = []
    for pattern, label, suggestion, explanation in ACADEMIC_REGISTER_SLIPS:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            issues.append(
                DiagnosticIssue(
                    category="register",
                    excerpt=match.group(0),
                    suggestion=suggestion,
                    explanation=explanation,
                )
            )
    return issues
