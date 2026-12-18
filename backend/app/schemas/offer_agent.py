"""Request bodies for the job-offer drafting agent routes."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class SendOfferAgentMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=20_000)


class ApproveOfferAgentDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    draft_version: int = Field(ge=0)


__all__ = [
    "ApproveOfferAgentDraftRequest",
    "SendOfferAgentMessageRequest",
]
