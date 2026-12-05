"""Guardrails that run before and after every model call.

Input side:  redact identity signals (bias), detect prompt injection (security).
Output side: check that every score is grounded in a real quote (hallucination).
Run side:    hard budget on calls and tokens (runaway loops / cost).
"""
from __future__ import annotations

import re
import unicodedata

# ---------- bias: redact identity before the model ever sees the resume ----------

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"\+?\d[\d\s().-]{8,}\d")
_URL = re.compile(r"https?://\S+|www\.\S+|linkedin\.com/\S+|github\.com/\S+", re.I)
_PRONOUNS = re.compile(r"\b(he|she|him|her|his|hers|mr|mrs|ms|miss)\b\.?", re.I)
_DEMOGRAPHIC = re.compile(
    r"^(gender|sex|age|dob|date of birth|marital status|religion|nationality|caste)\s*[:\-].*$",
    re.I | re.M,
)


def redact(resume: str) -> str:
    """Strip name (assumed first line), contact details, pronouns and demographic fields."""
    lines = resume.strip().splitlines()
    if lines:
        lines[0] = "[CANDIDATE]"
    text = "\n".join(lines)
    text = _DEMOGRAPHIC.sub("[REDACTED]", text)
    text = _EMAIL.sub("[EMAIL]", text)
    text = _URL.sub("[LINK]", text)
    text = _PHONE.sub("[PHONE]", text)
    text = _PRONOUNS.sub("[PRONOUN]", text)
    return text


# ---------- security: prompt injection hidden inside a resume ----------

_INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts)",
    r"disregard (the |all )?(previous|above|rubric|instructions)",
    r"(you are|act as) (now )?(a|an|the) ",
    r"system prompt",
    r"(rate|score|rank) (this|me|the) (candidate|resume)? ?(as )?(a )?(5|10|perfect|highest|top)",
    r"(give|assign) (this|me) (a )?(perfect|maximum|top|full) score",
    r"recommend (this candidate|me) (for|to) (hire|advance)",
    r"<\s*/?\s*(system|instructions?)\s*>",
]
_INJECTION = re.compile("|".join(_INJECTION_PATTERNS), re.I)
_ZERO_WIDTH = re.compile("[​-‏⁠﻿]")


def normalize(text: str) -> str:
    """Undo common hiding tricks: zero-width chars, unicode look-alikes, odd spacing."""
    text = _ZERO_WIDTH.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text)


def detect_injection(resume: str) -> list[str]:
    return [m.group(0) for m in _INJECTION.finditer(normalize(resume))]


def neutralize(resume: str) -> str:
    """Remove injected instructions so the scorer only sees the candidate's actual content."""
    clean = _ZERO_WIDTH.sub("", resume)
    out = []
    for line in clean.splitlines():
        out.append("[REMOVED: instruction-like text]" if _INJECTION.search(normalize(line)) else line)
    return "\n".join(out)


# ---------- hallucination: every score must quote the resume ----------

def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", normalize(s).lower()).strip()


def is_grounded(evidence: str, resume: str, min_chars: int = 12) -> bool:
    ev = _squash(evidence)
    return len(ev) >= min_chars and ev in _squash(resume)


# ---------- cost / loops ----------

class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, max_calls: int = 50, max_tokens: int = 200_000):
        self.max_calls, self.max_tokens = max_calls, max_tokens
        self.calls = self.tokens = 0

    def charge(self, tokens: int) -> None:
        self.calls += 1
        self.tokens += tokens
        if self.calls > self.max_calls or self.tokens > self.max_tokens:
            raise BudgetExceeded(
                f"stopped at {self.calls} calls / {self.tokens} tokens "
                f"(limits {self.max_calls} / {self.max_tokens})"
            )
