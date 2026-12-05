"""Candidate-facing explanation. Built only from grounded scores, so it can't claim anything the resume doesn't say."""
from __future__ import annotations

from .models import Rubric, Screening

_DECISION = {
    "advance": "You're moving to the next round.",
    "review": "A person on the hiring team will review your application.",
    "reject": "We won't be moving forward this time.",
}


def explain_for_candidate(s: Screening, rubric: Rubric) -> dict:
    by = {c.name: c for c in rubric.criteria}
    matched = [{"criterion": sc.criterion, "evidence": sc.evidence}
               for sc in sorted(s.scores, key=lambda x: -x.score) if sc.score >= 3 and sc.grounded]
    gaps = [{"criterion": sc.criterion, "required": by[sc.criterion].must_have}
            for sc in s.scores if sc.score == 0]
    gaps.sort(key=lambda g: not g["required"])
    return {
        "outcome": _DECISION[s.decision],
        "what_matched": matched,
        "what_we_could_not_find": gaps,
        "note": "This summary was generated from your resume only. Your name, contact details and "
                "personal information were removed before scoring. If something is missing that you "
                "have done, reply and a person will take another look.",
    }
