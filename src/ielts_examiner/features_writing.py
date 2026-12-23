"""Linguistic, structural, and task-relevance feature extraction for IELTS Writing."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Literal, Tuple

from .rubric import COMMONWEALTH_VALID_WORDS, find_academic_register_slips

# Curated subset of high-signal Academic Word List (AWL) & C1/C2 academic lemmas.
ACADEMIC_VOCAB = {
    "achieve", "acquire", "adequate", "advocate", "alleviate", "allocate",
    "alternative", "ambiguous", "analyse", "analyze", "anticipate", "approach",
    "appropriate", "assess", "assume", "attain", "benefit", "beneficial",
    "capacity", "challenge", "coherent", "cohesion", "collaborate", "compelling",
    "compensate", "comprehensive", "conceive", "concentrate", "conclude",
    "consequently", "considerable", "consistent", "constitute", "constraint",
    "contemporary", "contradict", "contribute", "controversial", "conventional",
    "crucial", "curriculum", "decline", "demonstrate", "deprive", "derive",
    "deteriorate", "detrimental", "diminish", "disparity", "distinct", "diverse",
    "domestic", "dominate", "economic", "efficient", "eliminate", "emerge",
    "emphasise", "emphasize", "empirical", "enable", "encourage", "enhance",
    "enormous", "ensure", "environment", "equity", "equivalent", "establish",
    "estimate", "ethical", "evaluate", "evident", "evolve", "exacerbate",
    "excessive", "exclude", "expand", "exploit", "expose", "facilitate",
    "factor", "feasible", "financial", "fluctuate", "foster", "fundamental",
    "furthermore", "generate", "globalisation", "globalization", "government",
    "guarantee", "hence", "highlight", "hypothesis", "identify", "illustrate",
    "impact", "implement", "implication", "impose", "incentive", "incidence",
    "incorporate", "indicate", "indispensable", "individual", "inevitable",
    "infrastructure", "inhibit", "initiative", "innovate", "innovation",
    "insight", "inspect", "institute", "integrate", "intellectual", "intense",
    "interact", "intervention", "intrinsic", "invest", "investment", "isolate",
    "justify", "legislation", "legitimate", "maintain", "majority", "manipulate",
    "mechanism", "mediate", "migrate", "minimise", "minimize", "mitigate",
    "modify", "monitor", "moreover", "motivate", "neglect", "nevertheless",
    "nonetheless", "notwithstanding", "objective", "obtain", "obvious",
    "occupy", "occur", "offset", "ongoing", "opportunity", "optimise", "optimize",
    "outcome", "overcome", "overwhelming", "paradigm", "paramount", "participate",
    "perceive", "percentage", "persist", "perspective", "phenomenon", "pivotal",
    "plausible", "policy", "population", "potential", "pragmatic", "precede",
    "precise", "predict", "predominant", "prevalent", "primary", "principle",
    "prioritise", "prioritize", "profound", "prohibit", "promote", "proportion",
    "prospect", "prosperity", "provide", "pursue", "qualitative", "quantitative",
    "radical", "rational", "regulate", "regulation", "reinforce", "relevant",
    "rely", "reluctant", "remuneration", "require", "research", "resilience",
    "resolve", "resource", "respond", "restrict", "retain", "revenue", "reverse",
    "rigorous", "rural", "scarce", "sector", "significant", "simultaneous",
    "socioeconomic", "solution", "sophisticated", "stability", "strategy",
    "stringent", "structure", "subsequent", "subsidise", "subsidize",
    "substantial", "substitute", "sufficient", "supplement", "sustain",
    "sustainable", "tackle", "technological", "temporary", "tendency", "theory",
    "thereby", "therefore", "threshold", "transform", "transition", "transparent",
    "trend", "trigger", "ubiquitous", "ultimate", "undergo", "undermine",
    "undertake", "unemployment", "unprecedented", "urban", "urbanisation",
    "urbanization", "utilise", "utilize", "valid", "variable", "viable",
    "vulnerable", "welfare", "whereas", "widespread",
}

SUBORDINATORS = {
    "although", "though", "whereas", "while", "despite", "unless", "until",
    "provided", "because", "since", "whether", "which", "whose", "whom",
    "whereby", "wherein", "nonetheless", "nevertheless", "consequently",
    "furthermore", "moreover", "however", "therefore", "thus", "hence",
}

MECHANICAL_OPENERS = (
    "firstly", "secondly", "thirdly", "lastly", "in conclusion",
    "to conclude", "to sum up", "on the one hand", "on the other hand",
)

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "must", "can", "it", "its", "this",
    "that", "these", "those", "they", "them", "their", "we", "our", "us",
    "you", "your", "i", "my", "me", "he", "she", "his", "her", "there",
    "not", "no", "so", "if", "than", "then", "also", "very", "more", "most",
    "some", "any", "all", "many", "much", "such", "about", "into", "over",
    "only", "other", "own", "same", "just", "now",
}

WRITING_FEATURE_ORDER: Tuple[str, ...] = (
    "word_count",
    "length_adequacy",
    "paragraph_count",
    "avg_sentence_len",
    "sentence_len_std",
    "guiraud_r",
    "awl_ratio",
    "long_word_ratio",
    "subordinator_density",
    "punctuation_variety",
    "prompt_relevance",
    "cohesion_balance",
    "register_slip_rate",
    "repetition_ratio",
    "grammar_error_proxy",
)


def _tokenize_words(text: str) -> List[str]:
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())


def _split_sentences(text: str) -> List[str]:
    raw = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [s.strip() for s in raw if len(_tokenize_words(s)) >= 2]


def _split_paragraphs(text: str) -> List[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    if len(paras) == 1 and "\n" in text.strip():
        paras = [p.strip() for p in text.strip().splitlines() if p.strip()]
    return paras


def _simple_stem(word: str) -> str:
    for suffix in ("ings", "ing", "ations", "ation", "ments", "ment", "ities", "ity", "ies", "ed", "es", "s", "ly"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _grammar_mechanics_proxy(text: str, sentences: List[str], words: List[str]) -> float:
    """Estimate mechanical/grammatical error rate per 100 words without external taggers."""
    if not words:
        return 10.0
    error_hits = 0

    # Lowercase sentence starts (excluding bullet markers)
    for sent in sentences:
        m = re.search(r"[A-Za-z]", sent)
        if m and sent[m.start()].islower():
            error_hits += 1

    # Standalone lowercase 'i'
    error_hits += len(re.findall(r"(?<![A-Za-z])i(?![A-Za-z'])", text))

    # Immediate duplicate words ("the the", "is is")
    error_hits += len(re.findall(r"\b([a-z]+)\s+\1\b", text.lower()))

    # Missing space after punctuation ("word.Next", "word,next")
    error_hits += len(re.findall(r"[a-z][.,;:][A-Za-z]", text))

    # Very common agreement/tense slips
    grammar_patterns = [
        r"\b(?:people|children|students|governments|companies)\s+is\b",
        r"\b(?:he|she|it|government|society)\s+are\b",
        r"\b(?:he|she|it)\s+don't\b",
        r"\b(?:a|an)\s+(?:many|several|people|students|children|issues|problems)\b",
        r"\bdid\s+not\s+(?:went|saw|came|took|made|gave|knew|wrote|had)\b",
        r"\bmore\s+(?:better|worse|easier|harder|bigger|faster|cheaper)\b",
        r"\bthere\s+is\s+(?:many|several|numerous|various)\b",
        r"\bthis\s+(?:reasons|factors|issues|problems|benefits)\b",
        r"\bthese\s+(?:reason|factor|issue|problem|benefit)\b",
    ]
    for pat in grammar_patterns:
        error_hits += len(re.findall(pat, text, flags=re.IGNORECASE))

    # Unclosed or very run-on sentences (> 50 words without clause boundary)
    for sent in sentences:
        if len(_tokenize_words(sent)) > 55:
            error_hits += 1

    return (error_hits / max(len(words), 1)) * 100.0


def extract_writing_features(
    essay: str,
    prompt: str = "",
    task_type: Literal["task1", "task2"] = "task2",
) -> Dict[str, float]:
    """Extract normalized linguistic, structural, and task-relevance features."""
    words = _tokenize_words(essay)
    n_words = len(words)
    sentences = _split_sentences(essay)
    paragraphs = _split_paragraphs(essay)

    min_words = 150.0 if task_type == "task1" else 250.0
    length_adequacy = min(1.15, n_words / min_words)

    sent_lengths = [len(_tokenize_words(s)) for s in sentences] or [0]
    avg_sentence_len = sum(sent_lengths) / max(len(sent_lengths), 1)
    if len(sent_lengths) > 1:
        mean_l = avg_sentence_len
        sentence_len_std = math.sqrt(
            sum((x - mean_l) ** 2 for x in sent_lengths) / len(sent_lengths)
        )
    else:
        sentence_len_std = 0.0

    # Guiraud's Root TTR = unique_words / sqrt(N) (far less length-biased than TTR)
    unique_words = set(words)
    guiraud_r = len(unique_words) / math.sqrt(max(n_words, 1))

    # Academic Word List + C1/C2 lexical sophistication (Commonwealth spelling respected)
    stemmed_awl = {_simple_stem(w) for w in ACADEMIC_VOCAB}
    awl_hits = sum(
        1 for w in words
        if w in ACADEMIC_VOCAB or _simple_stem(w) in stemmed_awl or w in COMMONWEALTH_VALID_WORDS
    )
    awl_ratio = awl_hits / max(n_words, 1)

    long_word_ratio = sum(1 for w in words if len(w) >= 7) / max(n_words, 1)

    # Subordinator & complex linking density
    sub_hits = sum(1 for w in words if w in SUBORDINATORS)
    subordinator_density = (sub_hits / max(n_words, 1)) * 100.0

    # Punctuation variety (commas, semicolons, colons, dashes, parentheses)
    punct_types = sum(1 for ch in (",", ";", ":", "-", "—") if ch in essay)
    punctuation_variety = punct_types / 5.0

    # Prompt relevance via stemmed content-word overlap
    if prompt.strip():
        prompt_content = {
            _simple_stem(w) for w in _tokenize_words(prompt)
            if w not in STOPWORDS and len(w) > 2
        }
        essay_content = {
            _simple_stem(w) for w in words
            if w not in STOPWORDS and len(w) > 2
        }
        if prompt_content:
            prompt_relevance = len(prompt_content & essay_content) / len(prompt_content)
        else:
            prompt_relevance = 0.7
    else:
        prompt_relevance = 0.7

    # Paragraphing & cohesion balance (penalize walls of text or overly mechanical listing)
    para_score = 1.0 if 3 <= len(paragraphs) <= 6 else (0.55 if len(paragraphs) == 2 else 0.25)
    lower_essay = essay.lower()
    mechanical_hits = sum(lower_essay.count(m) for m in MECHANICAL_OPENERS)
    mechanical_penalty = max(0.0, (mechanical_hits - 2) * 0.12)
    cohesion_balance = max(0.0, min(1.0, para_score - mechanical_penalty))

    # Register slips per 100 words
    slips = find_academic_register_slips(essay)
    register_slip_rate = (len(slips) / max(n_words, 1)) * 100.0

    # Content-word over-repetition ratio (top-3 non-stopword concentration)
    content_words = [w for w in words if w not in STOPWORDS and len(w) > 3]
    if content_words:
        top3 = sum(cnt for _, cnt in Counter(content_words).most_common(3))
        repetition_ratio = top3 / len(content_words)
    else:
        repetition_ratio = 1.0

    grammar_error_proxy = _grammar_mechanics_proxy(essay, sentences, words)

    return {
        "word_count": float(n_words),
        "length_adequacy": round(length_adequacy, 4),
        "paragraph_count": float(len(paragraphs)),
        "avg_sentence_len": round(avg_sentence_len, 4),
        "sentence_len_std": round(sentence_len_std, 4),
        "guiraud_r": round(guiraud_r, 4),
        "awl_ratio": round(awl_ratio, 4),
        "long_word_ratio": round(long_word_ratio, 4),
        "subordinator_density": round(subordinator_density, 4),
        "punctuation_variety": round(punctuation_variety, 4),
        "prompt_relevance": round(prompt_relevance, 4),
        "cohesion_balance": round(cohesion_balance, 4),
        "register_slip_rate": round(register_slip_rate, 4),
        "repetition_ratio": round(repetition_ratio, 4),
        "grammar_error_proxy": round(grammar_error_proxy, 4),
    }


def writing_feature_vector(features: Dict[str, float]) -> List[float]:
    return [float(features[k]) for k in WRITING_FEATURE_ORDER]
