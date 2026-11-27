"""Data models shared across the pipeline."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class IssueType(str, Enum):
    SLUG_MISMATCH = "slug_mismatch"            # LinkedIn slug doesn't belong to this name
    SLUG_SHIFTED = "slug_shifted"              # slug belongs to another row in the batch (shifted join)
    EMAIL_NAME_MISMATCH = "email_name_mismatch"
    EMAIL_SHIFTED = "email_shifted"            # email belongs to another row in the batch
    EMAIL_DOMAIN_MISMATCH = "email_domain_mismatch"
    INVALID_EMAIL = "invalid_email"
    INVALID_LINKEDIN_URL = "invalid_linkedin_url"
    ROLE_EMAIL = "role_email"                  # info@, sales@ ...
    DUPLICATE = "duplicate"
    FORMATTING = "formatting"
    NEEDS_REVIEW = "needs_review"              # uncertain: routed to a human, not a defect claim


# Issues counted in precision/recall. NEEDS_REVIEW is reported separately as human-review load.
SCORED_ISSUES = [t for t in IssueType if t is not IssueType.NEEDS_REVIEW]

Status = Literal["ok", "fixed", "flagged"]
DecidedBy = Literal["rules", "reconcile", "agent"]


class Row(BaseModel):
    id: str
    full_name: str = ""
    title: str = ""
    company: str = ""
    company_domain: str = ""
    email: str = ""
    linkedin_url: str = ""

    model_config = ConfigDict(extra="ignore")


class Issue(BaseModel):
    type: IssueType
    field: str
    detail: str
    fix: str | None = None          # proposed replacement value for `field`, if any
    decided_by: DecidedBy = "rules"


class SlugMatch(BaseModel):
    """Result of comparing a person's name to a handle (LinkedIn slug or email local part)."""

    score: float
    kind: Literal["exact", "initials", "partial", "none"]
    detail: str


class AgentVerdict(BaseModel):
    """What the model returns through the submit_verdict tool."""

    status: Status
    issues: list[Literal["slug_mismatch", "slug_shifted"]]
    confidence: float = Field(ge=0.0, le=1.0)
    proposed_linkedin_url: str
    reason: str

    model_config = ConfigDict(extra="forbid")


class Verdict(BaseModel):
    row_id: str
    status: Status
    issues: list[Issue] = []
    confidence: float = 1.0
    reason: str = ""
    decided_by: DecidedBy = "rules"
    backend: str | None = None     # "api" / "claude-code" when the agent decided

    def issue_types(self, scored_only: bool = True) -> set[str]:
        return {
            i.type.value
            for i in self.issues
            if not scored_only or i.type is not IssueType.NEEDS_REVIEW
        }
