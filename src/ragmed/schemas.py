from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

BlockKind = Literal["heading", "paragraph", "list", "table", "warning", "csv_row"]
ChunkType = Literal["parent", "text", "table", "warning", "csv_row", "faq", "glossary", "boilerplate"]


class Block(BaseModel):
    kind: BlockKind
    text: str
    level: int | None = None
    section_number: str | None = None
    heading: str | None = None
    page: int | None = None
    row: int | None = None
    source_file: str = ""


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    parent_id: str | None = None
    text: str
    breadcrumb: str = ""
    section_path: str = ""
    page_start: int | None = None
    page_end: int | None = None
    chunk_type: ChunkType = "text"
    token_count: int = 0
    source_file: str = ""
    doc_title: str | None = None
    doc_type: str | None = None
    medicine_name: str | None = None
    generic_name: str | None = None
    brand_names: list[str] = Field(default_factory=list)
    version: str | None = None
    publication_date: str | None = None
    row: int | None = None
    content_hash: str = ""
    flags: list[str] = Field(default_factory=list)

    @property
    def index_text(self) -> str:
        """Text that is embedded and BM25-indexed: breadcrumb + body."""
        return f"{self.breadcrumb}\n{self.text}" if self.breadcrumb else self.text


class RetrievalHit(BaseModel):
    chunk_id: str
    dense_rank: int | None = None
    bm25_rank: int | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None


class Evidence(BaseModel):
    chunk_id: str
    doc_id: str
    source_file: str
    section_path: str
    breadcrumb: str
    text: str
    version: str | None = None
    publication_date: str | None = None
    tokens: int = 0

    @property
    def citation_key(self) -> str:
        return f"{self.doc_id}#{self.section_path}"


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    source_file: str
    section: str
    page: int | None = None


class AnswerResult(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    evidence_sufficient: bool = True
    safety_flags: list[str] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    trace_id: str = ""
    config_hash: str = ""
