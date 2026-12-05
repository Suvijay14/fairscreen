"""Shortlisted candidate -> email draft + interview slots. Never sends: a human approves first."""
from __future__ import annotations

import json
from datetime import datetime, timedelta

from ..llm import LLMClient
from ..models import OutreachDraft, Screening

SYSTEM = """Write a short, warm interview invitation. Mention one specific thing from their resume.
Offer the given slots. No promises about the outcome. Return {"subject", "body"}."""


def free_slots(busy: list[str], start: datetime, n: int = 3, tz: str = "") -> list[str]:
    """Tool: next n free 30-min weekday slots between 10:00 and 17:00, skipping busy ones."""
    out, t = [], start.replace(minute=0, second=0, microsecond=0)
    while len(out) < n:
        t += timedelta(hours=1)
        if t.weekday() >= 5 or not 10 <= t.hour < 17:
            continue
        label = t.strftime("%a %d %b, %H:%M") + (f" {tz}" if tz else "")
        if label not in busy:
            out.append(label)
    return out


def draft_outreach(client: LLMClient, s: Screening, first_name: str, role: str,
                   busy: list[str], now: datetime) -> OutreachDraft:
    best = max(s.scores, key=lambda x: x.score)
    tz = now.tzname() or ""
    slots = free_slots(busy, now, tz=tz)
    payload = {"first_name": first_name, "role": role, "highlight": best.evidence, "slots": slots}
    raw = client.complete_json("outreach", SYSTEM, json.dumps(payload))
    return OutreachDraft(candidate_id=s.candidate_id, subject=raw["subject"], body=raw["body"], proposed_slots=slots)
