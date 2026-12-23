"""Download and parse public IELTS Writing Task 2 dataset from HuggingFace.

Dataset: chillies/IELTS-writing-task-2-evaluation (9,833 train / 491 test essays).
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from ielts_examiner.rubric import WRITING_CRITERIA, round_ielts_band

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

HF_PARQUET_URLS = {
    "train": "https://huggingface.co/api/datasets/chillies/IELTS-writing-task-2-evaluation/parquet/default/train/0.parquet",
    "test": "https://huggingface.co/api/datasets/chillies/IELTS-writing-task-2-evaluation/parquet/default/test/0.parquet",
}

CRITERION_PATTERNS: Dict[str, List[str]] = {
    "task_response": [
        r"Task\s+(?:Achievement|Response)[^\n]{0,60}?[\[:\s]+(\d(?:\.\d)?)",
        r"Suggested\s+Band\s+Score\s*\(Task\s+(?:Achievement|Response)\)\s*:\s*(\d(?:\.\d)?)",
    ],
    "coherence_cohesion": [
        r"Coherence\s+and\s+Cohesion[^\n]{0,60}?[\[:\s]+(\d(?:\.\d)?)",
        r"Suggested\s+Band\s+Score\s*\(Coherence\s+and\s+Cohesion\)\s*:\s*(\d(?:\.\d)?)",
    ],
    "lexical_resource": [
        r"Lexical\s+Resource[^\n]{0,60}?[\[:\s]+(\d(?:\.\d)?)",
        r"Suggested\s+Band\s+Score\s*\(Lexical\s+Resource\)\s*:\s*(\d(?:\.\d)?)",
    ],
    "grammatical_range_accuracy": [
        r"Grammatical\s+Range\s+and\s+Accuracy[^\n]{0,60}?[\[:\s]+(\d(?:\.\d)?)",
        r"Suggested\s+Band\s+Score\s*\(Grammatical\s+Range\s+and\s+Accuracy\)\s*:\s*(\d(?:\.\d)?)",
    ],
}


def download_ielts_writing_parquet(force: bool = False) -> Tuple[Path, Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for split, url in HF_PARQUET_URLS.items():
        target = RAW_DIR / f"ielts_writing_{split}.parquet"
        if force or not target.exists():
            print(f"Downloading {split} split -> {target} ...")
            urllib.request.urlretrieve(url, target)
        paths[split] = target
    return paths["train"], paths["test"]


def parse_band_value(raw: object) -> Optional[float]:
    if raw is None:
        return None
    m = re.search(r"(\d(?:\.\d)?)", str(raw).strip())
    if not m:
        return None
    val = float(m.group(1))
    if 1.0 <= val <= 9.0:
        return round_ielts_band(val)
    return None


def parse_criterion_scores(eval_text: str, fallback_overall: float) -> Dict[str, float]:
    out: Dict[str, float] = {}
    text = str(eval_text or "")
    for crit in WRITING_CRITERIA:
        found: Optional[float] = None
        for pat in CRITERION_PATTERNS[crit]:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                val = float(m.group(1))
                if 1.0 <= val <= 9.0:
                    found = round_ielts_band(val)
                    break
        out[crit] = found if found is not None else fallback_overall
    return out


def load_clean_ielts_split(split: str = "train", limit: Optional[int] = None) -> List[Dict]:
    train_path, test_path = download_ielts_writing_parquet()
    path = train_path if split == "train" else test_path
    df = pd.read_parquet(path)

    rows: List[Dict] = []
    for idx, r in df.iterrows():
        overall = parse_band_value(r.get("band"))
        essay = str(r.get("essay") or "").strip()
        prompt = str(r.get("prompt") or "").strip()
        if overall is None or len(essay.split()) < 30:
            continue
        criteria = parse_criterion_scores(str(r.get("evaluation") or ""), overall)
        rows.append(
            {
                "id": f"hf-{split}-{idx}",
                "prompt": prompt,
                "essay": essay,
                "overall_band": overall,
                "scores": criteria,
            }
        )
        if limit is not None and len(rows) >= limit:
            break
    return rows


if __name__ == "__main__":
    tr = load_clean_ielts_split("train")
    te = load_clean_ielts_split("test")
    print(f"Loaded clean IELTS Writing essays: train={len(tr)}, test={len(te)}")
