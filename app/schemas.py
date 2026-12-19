"""Request/response models for the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    title: str = Field(min_length=1, max_length=300)
    content: str = Field(min_length=1, max_length=20_000)
    category: str | None = Field(default=None, max_length=50)


class DocumentOut(BaseModel):
    id: int
    title: str
    category: str | None
    content: str


class CreatedOut(BaseModel):
    ids: list[int]


class Hit(BaseModel):
    id: int
    title: str
    category: str | None
    snippet: str
    score: float = Field(description="Cosine similarity (semantic) or ts_rank_cd (keyword)")


class SearchOut(BaseModel):
    query: str
    mode: Literal["semantic", "keyword"]
    took_ms: float
    results: list[Hit]


class CompareOut(BaseModel):
    query: str
    semantic: SearchOut
    keyword: SearchOut


class HealthOut(BaseModel):
    status: str
    documents: int
    model: str
    dim: int
