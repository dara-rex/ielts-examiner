"""Hybrid rubric-grounded sentence rewrite & explanation generator.

Anchors all feedback strictly to the calibrated ML band scores (preventing LLM grade
inflation). Uses Gemini or OpenAI REST API when an API key is configured, and falls back
cleanly to a deterministic academic-upgrade engine offline.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional

from .rubric import ACADEMIC_REGISTER_SLIPS, DiagnosticIssue


@dataclass
class SentenceUpgrade:
    original: str
    upgraded: str
    reason: str
    criterion: str


# Deterministic academic vocabulary upgrades for offline / zero-cost rewrites
INFORMAL_TO_ACADEMIC: List[tuple[str, str, str]] = [
    (r"\ba\s+lot\s+of\b", "a substantial number of", "Replace informal quantifier 'a lot of' with academic phrasing."),
    (r"\bvery\s+good\b", "highly effective", "Upgrade vague intensifier 'very good' for stronger Lexical Resource."),
    (r"\bvery\s+bad\b", "severely detrimental", "Use precise evaluative vocabulary instead of 'very bad'."),
    (r"\bbig\s+problem\b", "pressing challenge", "Stronger academic collocation than 'big problem'."),
    (r"\bget\s+better\b", "improve substantially", "Replace phrasal/informal 'get better' with a formal verb."),
    (r"\bthings\b", "factors", "Avoid vague nouns like 'things' in IELTS Academic Writing."),
    (r"\bkids\b", "children", "Use formal register ('children') rather than conversational 'kids'."),
    (r"\bdont\b", "do not", "Avoid unpunctuated contractions in academic writing."),
    (r"\bcant\b", "cannot", "Use full formal negation ('cannot') in IELTS Academic essays."),
    (r"\bnowadays\b", "in contemporary society", "Less repetitive academic time marker than 'nowadays'."),
]


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if len(s.strip()) >= 15]


def generate_offline_upgrades(
    text: str,
    issues: List[DiagnosticIssue],
    module: str = "writing",
    max_items: int = 4,
) -> List[SentenceUpgrade]:
    """Produce concrete sentence-level Band 8+ upgrades without requiring an external LLM key."""
    sentences = _split_sentences(text)
    upgrades: List[SentenceUpgrade] = []
    seen_originals = set()

    # 1. Fix sentences containing detected Nigerian-academic register slips first
    for sent in sentences:
        if len(upgrades) >= max_items:
            break
        rewritten = sent
        reasons: List[str] = []
        for pattern, _label, suggestion, explanation in ACADEMIC_REGISTER_SLIPS:
            if re.search(pattern, rewritten, flags=re.IGNORECASE):
                replacement = suggestion.split("/")[0].strip()
                if replacement != "formal academic equivalent":
                    rewritten = re.sub(pattern, replacement, rewritten, flags=re.IGNORECASE)
                reasons.append(explanation)
        if reasons and sent not in seen_originals:
            seen_originals.add(sent)
            upgrades.append(
                SentenceUpgrade(
                    original=sent,
                    upgraded=rewritten,
                    reason=reasons[0],
                    criterion="lexical_resource",
                )
            )

    # 2. Upgrade informal expressions or mechanical phrasing in remaining sentences
    if module == "writing":
        for sent in sentences:
            if len(upgrades) >= max_items:
                break
            if sent in seen_originals:
                continue
            rewritten = sent
            hit_reason: Optional[str] = None
            for pat, repl, reason in INFORMAL_TO_ACADEMIC:
                if re.search(pat, rewritten, flags=re.IGNORECASE):
                    rewritten = re.sub(pat, repl, rewritten, count=1, flags=re.IGNORECASE)
                    hit_reason = reason
                    break
            if hit_reason and rewritten != sent:
                seen_originals.add(sent)
                upgrades.append(
                    SentenceUpgrade(
                        original=sent,
                        upgraded=rewritten,
                        reason=hit_reason,
                        criterion="lexical_resource",
                    )
                )

    # 3. For Speaking: rewrite filler-heavy sentences into crisp Band 8 fluent equivalents
    if module == "speaking":
        filler_re = re.compile(r"\b(?:uh+|um+|er+m?|you\s+know|like,\s*)\b,?\s*", flags=re.IGNORECASE)
        for sent in sentences:
            if len(upgrades) >= max_items:
                break
            if sent in seen_originals:
                continue
            if filler_re.search(sent):
                cleaned = filler_re.sub("", sent)
                cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
                if cleaned and cleaned[0].islower():
                    cleaned = cleaned[0].upper() + cleaned[1:]
                seen_originals.add(sent)
                upgrades.append(
                    SentenceUpgrade(
                        original=sent,
                        upgraded=cleaned,
                        reason="Removed filled pauses to improve continuous speech flow and Fluency & Coherence.",
                        criterion="fluency_coherence",
                    )
                )

    return upgrades


def generate_rubric_upgrades(
    text: str,
    prompt: str,
    criteria_scores: Dict[str, float],
    overall_band: float,
    issues: List[DiagnosticIssue],
    module: str = "writing",
    max_items: int = 4,
) -> List[SentenceUpgrade]:
    """Generate sentence upgrades using Gemini API if GEMINI_API_KEY is set, else deterministic engine."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        try:
            return _call_gemini_upgrades(
                api_key=gemini_key,
                text=text,
                prompt=prompt,
                criteria_scores=criteria_scores,
                overall_band=overall_band,
                module=module,
                max_items=max_items,
            )
        except Exception:
            pass

    return generate_offline_upgrades(text, issues, module=module, max_items=max_items)


def _call_gemini_upgrades(
    api_key: str,
    text: str,
    prompt: str,
    criteria_scores: Dict[str, float],
    overall_band: float,
    module: str,
    max_items: int,
) -> List[SentenceUpgrade]:
    model = os.getenv("IELTS_LLM_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

    instruction = (
        f"You are an official IELTS {module.title()} Examiner coaching a Nigerian candidate. "
        f"The calibrated ML scores are FIXED (Overall {overall_band}, Criteria: {json.dumps(criteria_scores)}). "
        "Do NOT change or contradict the scores. Respect British/Nigerian Commonwealth spelling. "
        f"Return a JSON array of up to {max_items} objects with exact keys: "
        '"original", "upgraded", "reason", "criterion". '
        "Pick specific weak sentences from the candidate's response and rewrite them to Band 8.0 quality.\n\n"
        f"Prompt: {prompt}\nCandidate Response:\n{text}"
    )

    payload = {
        "contents": [{"parts": [{"text": instruction}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
    items = json.loads(raw_text)
    return [
        SentenceUpgrade(
            original=str(it["original"]),
            upgraded=str(it["upgraded"]),
            reason=str(it["reason"]),
            criterion=str(it.get("criterion", "lexical_resource")),
        )
        for it in items[:max_items]
    ]
