from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    """A KB text chunk with free-form metadata (page_name / page_description required)."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_id: str = ""
    embedding: list[float] | None = None

    @property
    def page_name(self) -> str:
        return str(self.metadata.get("page_name", ""))

    @property
    def page_description(self) -> str:
        return str(self.metadata.get("page_description", ""))


@dataclass
class RetrievedChunk:
    text: str
    metadata: dict[str, Any]
    score: float = 0.0
    chunk_id: str = ""
