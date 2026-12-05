"""Recruiter overrides. Every disagreement with the agent is stored and becomes an eval case.

Stored as JSON. Locally: ./runtime/overrides.json. On Vercel the filesystem is read-only
except /tmp, so set FAIRSCREEN_DATA_DIR=/tmp (data then lasts only as long as the instance).
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def _path() -> Path:
    default = "/tmp/fairscreen" if os.environ.get("VERCEL") else "runtime"
    d = Path(os.environ.get("FAIRSCREEN_DATA_DIR", default))
    d.mkdir(parents=True, exist_ok=True)
    return d / "overrides.json"


def jd_key(jd: str) -> str:
    return hashlib.sha256(" ".join(jd.split()).encode()).hexdigest()[:12]


def load() -> list[dict]:
    p = _path()
    return json.loads(p.read_text()) if p.exists() else []


def add(jd: str, candidate_id: str, resume: str, agent_decision: str, human_decision: str, note: str = "") -> dict:
    items = load()
    item = {"id": f"override_{len(items) + 1:03d}_{candidate_id}", "jd": jd_key(jd), "candidate_id": candidate_id,
            "resume": resume,
            "agent_decision": agent_decision, "human_decision": human_decision, "note": note,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    items.append(item)
    _path().write_text(json.dumps(items, indent=2))
    return item


def clear() -> None:
    p = _path()
    if p.exists():
        p.unlink()


def as_eval_cases(jd: str) -> dict[str, dict]:
    """Overrides made on this JD. If a candidate was overridden more than once, the latest wins."""
    key, out = jd_key(jd), {}
    for o in load():
        if o["jd"] == key:
            out[o["candidate_id"]] = {"resume": o["resume"], "label": o["human_decision"], "source": "override"}
    return out
