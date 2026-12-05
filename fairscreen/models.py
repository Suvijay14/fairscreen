"""Typed data contracts. Every agent output is validated against these before it is trusted."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Criterion(BaseModel):
    name: str
    description: str
    weight: float = Field(gt=0, le=1)
    must_have: bool = False


class Rubric(BaseModel):
    role: str
    criteria: list[Criterion]

    @field_validator("criteria")
    @classmethod
    def weights_sum_to_one(cls, v: list[Criterion]) -> list[Criterion]:
        total = sum(c.weight for c in v)
        if not 0.98 <= total <= 1.02:
            raise ValueError(f"criterion weights must sum to 1.0, got {total:.2f}")
        return v


class CriterionScore(BaseModel):
    criterion: str
    score: int = Field(ge=0, le=5)
    evidence: str = Field(description="Verbatim quote from the resume that justifies the score")
    grounded: bool = True


class Screening(BaseModel):
    candidate_id: str
    scores: list[CriterionScore]
    weighted_score: float = 0.0
    decision: Literal["advance", "review", "reject"] = "review"
    flags: list[str] = Field(default_factory=list)


class OutreachDraft(BaseModel):
    candidate_id: str
    subject: str
    body: str
    proposed_slots: list[str]
    status: Literal["pending_approval", "approved", "rejected"] = "pending_approval"
