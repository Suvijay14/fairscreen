"""JD -> weighted, explicit rubric. A recruiter can read and edit it before any resume is scored."""
from __future__ import annotations

from ..llm import LLMClient
from ..models import Rubric

SYSTEM = """You turn a job description into a scoring rubric.
Return {"role": str, "criteria": [{"name", "description", "weight", "must_have"}]}.
Rules: 4-8 criteria, weights sum to 1.0, must-haves weigh more than nice-to-haves.
Criteria must be about skills and evidence of work. Never include age, gender, college
prestige, nationality or anything else not required to do the job."""


def normalize_rubric(raw: dict) -> dict:
    """Real models return weights as strings, percentages, or not summing to 1. Fix what's safe to fix."""
    criteria = [c for c in raw.get("criteria", []) if isinstance(c, dict) and c.get("name")]
    if not criteria:
        raise ValueError("rubric has no criteria")
    for c in criteria:
        try:
            w = float(str(c.get("weight", 0)).strip().rstrip("%"))
        except ValueError:
            w = 0.0
        c["weight"] = w / 100 if w > 1 else w
        c["must_have"] = str(c.get("must_have", False)).lower() in ("true", "1", "yes")
        c["name"] = str(c["name"]).strip()[:60]
        c["description"] = str(c.get("description") or c["name"])
    if all(c["weight"] <= 0 for c in criteria):
        for c in criteria:
            c["weight"] = 2.0 if c["must_have"] else 1.0
    for c in criteria:
        c["weight"] = max(c["weight"], 0.01)
    total = sum(c["weight"] for c in criteria)
    for c in criteria:
        c["weight"] = round(c["weight"] / total, 4)
    criteria[0]["weight"] = round(criteria[0]["weight"] + 1 - sum(c["weight"] for c in criteria), 4)
    return {"role": str(raw.get("role") or "Role"), "criteria": criteria}


def build_rubric(client: LLMClient, jd: str, retries: int = 2) -> Rubric:
    last_err: Exception | None = None
    for _ in range(retries + 1):
        try:
            return Rubric.model_validate(normalize_rubric(client.complete_json("rubric", SYSTEM, jd)))
        except Exception as e:  # malformed JSON, missing fields
            last_err = e
    raise RuntimeError(f"rubric agent failed after {retries + 1} attempts: {last_err}")
