"""FastAPI app: the API plus the single-page UI.

Local:   uvicorn fairscreen.server:app --reload   ->  http://localhost:8000
Vercel:  api/index.py re-exports `app`.
"""
from __future__ import annotations

import io
import os
import re
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import overrides
from .agents.outreach import draft_outreach
from .agents.rubric import build_rubric
from .agents.screen import screen
from .evals import evaluate, load_seed, to_markdown
from .explain import explain_for_candidate
from .guardrails import Budget, BudgetExceeded
from .llm import ModelUnavailable, make_client
from .models import Rubric

ROOT = Path(__file__).parent
DATA = ROOT.parent / "data"
MAX_RESUMES, MAX_CHARS = 25, 20_000

app = FastAPI(title="fairscreen", version="0.2")


class ResumeIn(BaseModel):
    id: str = Field(max_length=80)
    text: str = Field(max_length=MAX_CHARS)


class ScreenIn(BaseModel):
    jd: str = Field(min_length=20, max_length=MAX_CHARS)
    resumes: list[ResumeIn] = Field(min_length=1, max_length=MAX_RESUMES)
    rubric: Rubric | None = None  # recruiter-edited rubric; built from the JD if missing


class EvalIn(ScreenIn):
    quick: bool = True


class RubricIn(BaseModel):
    jd: str = Field(min_length=20, max_length=MAX_CHARS)


class ScreenOneIn(BaseModel):
    rubric: Rubric
    resume: ResumeIn


class OverrideIn(BaseModel):
    jd: str
    candidate_id: str
    resume: str = Field(max_length=MAX_CHARS)
    agent_decision: str
    human_decision: str = Field(pattern="^(advance|review|reject)$")
    note: str = Field(default="", max_length=500)


def _mode() -> str:
    return "groq" if os.environ.get("GROQ_API_KEY") else "claude" if os.environ.get("ANTHROPIC_API_KEY") else "mock"


def _first_name(resume: str) -> str:
    first = resume.strip().splitlines()[0].split() if resume.strip() else []
    return first[0].title() if first else "there"


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
def health():
    mode = _mode()
    model = os.environ.get("FAIRSCREEN_MODEL", "qwen/qwen3.8-27b") if mode == "groq" else mode
    return {"ok": True, "model": mode, "model_id": model, "rpm": float(os.environ.get("FAIRSCREEN_RPM", "25")),
            "otpm": float(os.environ.get("FAIRSCREEN_OTPM", "900"))}


@app.get("/api/models")
def models():
    """Groq models this key can use (handy when a model gets retired)."""
    if _mode() != "groq":
        return {"models": []}
    from .llm import GroqClient
    try:
        return {"models": GroqClient.list_models()}
    except Exception as e:
        raise HTTPException(502, f"Couldn't list models: {e}")


def _fail(e: Exception):
    if isinstance(e, BudgetExceeded):
        raise HTTPException(429, f"Budget guard stopped the run: {e}")
    if isinstance(e, ModelUnavailable):
        raise HTTPException(400, str(e))
    raise HTTPException(502, f"Model call failed: {e}")


@app.post("/api/rubric")
def rubric_endpoint(body: RubricIn):
    budget = Budget(max_calls=4)
    client = make_client(budget)
    try:
        rubric = build_rubric(client, body.jd)
    except Exception as e:
        _fail(e)
    return {"model": client.name, "rubric": rubric.model_dump(), "usage": {"calls": budget.calls}}


@app.post("/api/screen-one")
def screen_one(body: ScreenOneIn):
    """One resume per request: short requests fit serverless timeouts, and one rate-limited
    candidate doesn't fail the whole batch."""
    budget = Budget(max_calls=6)
    client = make_client(budget)
    r = body.resume
    try:
        s = screen(client, body.rubric, r.id, r.text)
        item = {"screening": s.model_dump(), "explanation": explain_for_candidate(s, body.rubric), "outreach": None}
        if s.decision == "advance":
            item["outreach"] = draft_outreach(client, s, _first_name(r.text), body.rubric.role, [],
                                              datetime.now().astimezone()).model_dump()
    except Exception as e:
        _fail(e)
    item["usage"] = {"calls": budget.calls, "cached": client.hits}
    return item


@app.get("/api/demo")
def demo():
    jd, resumes, labels = load_seed(DATA)
    return {"jd": jd, "resumes": [{"id": k, "text": v} for k, v in resumes.items()],
            "labels": {k: v["label"] for k, v in labels.items()}}


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    out = []
    for f in files[:MAX_RESUMES]:
        raw = await f.read()
        if f.filename.lower().endswith(".pdf"):
            from pypdf import PdfReader
            text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(raw)).pages)
        else:
            text = raw.decode("utf-8", errors="ignore")
        cid = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(f.filename).stem)[:60]
        out.append({"id": cid, "text": text[:MAX_CHARS]})
    return {"resumes": out}


@app.post("/api/screen")
def screen_endpoint(body: ScreenIn):
    budget = Budget(max_calls=4 + 3 * len(body.resumes))
    client = make_client(budget)
    try:
        rubric = body.rubric or build_rubric(client, body.jd)
        results = []
        for r in body.resumes:
            s = screen(client, rubric, r.id, r.text)
            item = {"screening": s.model_dump(), "explanation": explain_for_candidate(s, rubric), "outreach": None}
            if s.decision == "advance":
                item["outreach"] = draft_outreach(client, s, _first_name(r.text), rubric.role, [],
                                                  datetime.now().astimezone()).model_dump()
            results.append(item)
    except Exception as e:
        _fail(e)
    results.sort(key=lambda x: x["screening"]["weighted_score"], reverse=True)
    return {"model": client.name, "rubric": rubric.model_dump(), "results": results,
            "usage": {"calls": budget.calls, "tokens": budget.tokens}}


@app.post("/api/override")
def add_override(body: OverrideIn):
    item = overrides.add(body.jd, body.candidate_id, body.resume, body.agent_decision, body.human_decision, body.note)
    return {k: v for k, v in item.items() if k != "resume"}


@app.get("/api/overrides")
def list_overrides():
    return [{k: v for k, v in o.items() if k != "resume"} for o in overrides.load()]


@app.delete("/api/overrides")
def clear_overrides():
    overrides.clear()
    return {"ok": True}


@app.post("/api/evals")
def evals_endpoint(body: EvalIn):
    seed_jd, _, seed_labels = load_seed(DATA)
    resumes = {r.id: r.text for r in body.resumes}
    labels: dict = {}
    if " ".join(body.jd.split()) == " ".join(seed_jd.split()):
        labels |= {k: v for k, v in seed_labels.items() if k in resumes}
    labels |= {k: v for k, v in overrides.as_eval_cases(body.jd).items() if k in resumes}
    try:
        result = evaluate(body.jd, resumes, labels, quick=body.quick, rubric=body.rubric)
    except Exception as e:
        _fail(e)
    result["markdown"] = to_markdown(result)
    return result
