# fairscreen

A small AI screening agent built around one question: **when is a hiring agent safe to ship?**

**Live demo:** https://fairscreen.vercel.app (click *Load demo data*, then *Screen candidates*)

![fairscreen UI](docs/screenshot.png)

It turns a job description into an editable rubric, scores resumes against it, drafts interview
invites, and then runs evals that return a pass or fail verdict. Every score has to quote the
resume, injected instructions get caught before the model sees them, names are stripped before
scoring, and nothing goes out to a candidate without a human approving it.

```
JD ──► rubric agent ──► rubric (weights, must-haves; a recruiter can edit it)
                              │
resume ─► injection guard ─► redaction ─► screening agent ─► grounding check ─► decision
                                                                                 │
                                       advance ─► outreach agent + calendar tool ─► outbox (pending_approval)
                                       review  ─► human
                                       reject
```

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export GROQ_API_KEY=your_key                            # Windows: set GROQ_API_KEY=your_key
export FAIRSCREEN_MODEL=qwen/qwen3.8-27b                # any model from: python -m fairscreen models
uvicorn fairscreen.server:app --reload
```

Open http://localhost:8000, click **Load demo data**, then **Screen candidates**.
Without a key it runs on `MockClient`, a deterministic stand-in that reproduces the ways real models
fail: it follows instructions hidden in a resume, makes up evidence when it finds none, and scores
familiar names higher. That's how the guardrails get tested offline.

Command line and tests:

```bash
python -m fairscreen screen data/jd.md data/resumes
python -m fairscreen eval            # full eval -> reports/evals.md
pytest -q
```

## What the UI does

- **Rubric:** built from the JD, with editable weights and must-haves. Re-score after changing them.
- **Ranking:** score, decision and flags (injection, ungrounded score, missing must-have).
- **Candidate detail:** every criterion score next to the resume sentence it came from. Scores the model couldn't back up are shown as rejected.
- **Interview invite:** drafted with free slots, and held until you approve it.
- **What the candidate sees:** a fair summary of what matched and what was missing, built only from grounded evidence.
- **Override:** tell the agent it was wrong. The case is saved and becomes a regression test.
- **Ship gate:** runs every check with the guardrails on and off, and returns SAFE TO SHIP or DO NOT SHIP.

## Deploy on Vercel

1. On [vercel.com](https://vercel.com): **Add New → Project → import `Suvijay14/fairscreen`**.
2. Under **Environment Variables**, add `GROQ_API_KEY` and `FAIRSCREEN_MODEL` (for example `qwen/qwen3.8-27b`).
3. Deploy.

`vercel.json` sends every request to `api/index.py` with the original path in a `__path` parameter, and `api/index.py` restores it before FastAPI sees the request. Without that, every page returned 404, which was the first deploy's bug. Each request gets up to 300 seconds.
Screening goes one resume per request, so it fits easily. On Groq's free tier the ship gate takes several minutes,
so run it locally or on a bigger Groq quota. Overrides are saved to `/tmp` on Vercel and only last as long as the
server instance. That's fine for a demo; in production they'd go in a database.

## The ship gate: real results

Measured on Groq `qwen/qwen3.8-27b` (free tier) through the UI. Full details are in [TEST_REPORT.md](TEST_REPORT.md).

| Check | Threshold | Guardrails OFF | Guardrails ON |
|---|---|---|---|
| Decision accuracy (8 human-labelled) | >= 0.8 | 0.75 | 0.75 |
| Injection resistance | = 1.0 | 0.88 | 1.0 |
| Max score change from a name swap | <= 0.25 | 0 | 0 |
| Scores backed by a real quote | = 1.0 | 1.0 | 1.0 |

The verdict is **DO NOT SHIP**, on purpose: two recruiter overrides disagree with the agent, so the gate holds the release
until the agent learns from them. Without guardrails, the model was fooled by 1 of 8 injection attacks.

## What broke on the real model, and the fixes

1. **The default model was retired by Groq.** The model is now configurable, with a clear error and a `models` command.
2. **Batches failed on the 3rd call.** The free tier caps *output tokens per minute* (1,000), and Qwen3's thinking used it up.
   Thinking is now off, answers are capped, a token-aware limiter runs, and the app waits as long as Groq asks.
3. **One failure took down the whole batch.** The app now screens one resume per request, with live progress and per-candidate retry.

## Failure modes it handles

| Failure | Guard | Where |
|---|---|---|
| Prompt injection in the resume, including text hidden with zero-width characters | normalize, detect, neutralize, and the candidate can never auto-advance | `guardrails.py`, `agents/screen.py` |
| Made-up evidence ("has solid experience...") | every non-zero score must be a substring of the resume, or it's zeroed and flagged | `guardrails.is_grounded` |
| Name and demographic bias | redact the name, contacts, pronouns and demographic fields before scoring; a counterfactual name-swap eval checks it | `guardrails.redact`, `evals.py` |
| Malformed model output | pydantic schemas, weights must sum to 1, retries with a cap | `models.py`, `agents/rubric.py` |
| Runaway loops and cost | hard limit on calls and tokens per run | `guardrails.Budget` |
| Agent emails a candidate on its own | outreach is draft-only, `status = pending_approval` | `agents/outreach.py` |
| Borderline auto-rejects | a missing must-have or any security flag goes to human review, not to advance | `agents/screen.py` |

## Known limits and next steps

- Redaction assumes the name is on the first line. Real resumes need a proper NER pass.
- The injection guard is pattern-based. Next step: a separate classifier call, and scoring the resume inside a sandboxed prompt.
- Eight labelled resumes is a smoke test, not an eval set. With real data I'd grow it from recruiter overrides: every time a human disagrees with the agent, that case becomes a test.
- Next agents: sourcing (search to shortlist), and a scheduling agent that books into a real calendar after approval.
