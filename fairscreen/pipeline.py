"""End to end: JD + folder of resumes -> ranked shortlist, flags, and outreach drafts awaiting approval."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .agents.outreach import draft_outreach
from .agents.rubric import build_rubric
from .agents.screen import screen
from .guardrails import Budget
from .llm import make_client


def run(jd_path: Path, resumes_dir: Path, out_dir: Path, mode: str | None = None,
        busy: list[str] | None = None, now: datetime | None = None) -> dict:
    budget = Budget()
    client = make_client(budget, mode)
    jd = jd_path.read_text()
    rubric = build_rubric(client, jd)

    results, drafts = [], []
    for f in sorted(resumes_dir.glob("*.txt")):
        resume = f.read_text()
        s = screen(client, rubric, f.stem, resume)
        results.append(s)
        if s.decision == "advance":
            first = resume.strip().splitlines()[0].split()[0]
            drafts.append(draft_outreach(client, s, first, rubric.role, busy or [], now or datetime(2026, 12, 7, 9)))

    results.sort(key=lambda s: s.weighted_score, reverse=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "rubric": rubric.model_dump(),
        "ranking": [s.model_dump() for s in results],
        "outbox": [d.model_dump() for d in drafts],
        "usage": {"calls": budget.calls, "tokens": budget.tokens},
    }
    (out_dir / "screening.json").write_text(json.dumps(report, indent=2))
    return report
