from __future__ import annotations

import re
import uuid
from pathlib import Path

from harness.utils import num_tokens_from_string, truncate
from kb.embedder import Embedder, OpenSearchEmbedder
from kb.models import Chunk
from kb.title_chunker import TitleChunkerMethod, title_chunker


class Ingestor:
    """Ingest markdown files into the vector knowledge base."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        *,
        overlap_tokens: int = 64,
    ) -> None:
        self._embedder = embedder or OpenSearchEmbedder()
        self._overlap_tokens = overlap_tokens

    def parse_md(self, path: str | Path) -> tuple[str, dict]:
        """Read markdown and derive page_name + page_description metadata."""
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        page_name = p.stem
        page_description = self._describe(text, page_name)
        metadata = {
            "page_name": page_name,
            "page_description": page_description,
            "source_path": str(p.resolve()),
        }
        return text, metadata

    def chunk(self, text: str, *, name: str = "doc.md") -> list[str]:
        """Title-based chunking via the Go title_chunker binary."""
        out = title_chunker(
            text=text,
            name=name,
            method=TitleChunkerMethod.GROUP,
            hierarchy=3,
        )
        chunks: list[str] = []
        for item in out.get("chunks") or []:
            if isinstance(item, dict):
                t = (item.get("text") or "").strip()
            else:
                t = str(item).strip()
            if t:
                chunks.append(t)
        return chunks

    def overlap_chunks(
        self, chunks: list[str], *, overlap_tokens: int | None = None
    ) -> list[str]:
        """Prepend a token-overlap from the previous chunk onto each next chunk."""
        n = self._overlap_tokens if overlap_tokens is None else overlap_tokens
        if not chunks or n <= 0:
            return list(chunks)
        result: list[str] = [chunks[0]]
        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            prefix = self._tail_tokens(prev, n)
            merged = (prefix.strip() + "\n\n" + chunks[i].strip()).strip()
            result.append(merged)
        return result

    @staticmethod
    def _tail_tokens(text: str, n: int) -> str:
        """Return approximately the last n tokens of text."""
        words = text.split()
        if not words:
            return ""
        acc: list[str] = []
        for w in reversed(words):
            acc.insert(0, w)
            if num_tokens_from_string(" ".join(acc)) >= n:
                break
        return " ".join(acc)

    def embed_chunk_with_metadata(self, chunk: Chunk) -> Chunk:
        """Embed one chunk and store it with metadata via Embedder."""
        if "page_name" not in chunk.metadata:
            raise ValueError("chunk.metadata must include page_name")
        if "page_description" not in chunk.metadata:
            raise ValueError("chunk.metadata must include page_description")
        return self._embedder.embed_and_store(chunk)

    def ingest_file(self, path: str | Path) -> list[Chunk]:
        """Full pipeline for one markdown file."""
        text, base_meta = self.parse_md(path)
        raw = self.chunk(text, name=Path(path).name)
        overlapped = self.overlap_chunks(raw)
        stored: list[Chunk] = []
        for i, body in enumerate(overlapped):
            meta = {
                **base_meta,
                "chunk_index": i,
                "chunk_count": len(overlapped),
            }
            ch = Chunk(
                text=body,
                metadata=meta,
                chunk_id=str(uuid.uuid4()),
            )
            stored.append(self.embed_chunk_with_metadata(ch))
        return stored

    def ingest_files(self, paths: list[str | Path]) -> list[Chunk]:
        self._embedder.ensure_ready()
        all_chunks: list[Chunk] = []
        for path in paths:
            all_chunks.extend(self.ingest_file(path))
        return all_chunks

    @staticmethod
    def _describe(text: str, fallback: str) -> str:
        """Heuristic page description from first real heading or paragraph."""
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        for ln in lines:
            if ln.startswith("# Source"):
                continue
            if ln.startswith("#"):
                title = re.sub(r"^#+\s*", "", ln).strip()
                if title and len(title) > 3:
                    return truncate(title, 64)
        for ln in lines:
            if ln.startswith("[") or ln.startswith("!") or ln.startswith("# Source"):
                continue
            if len(ln) > 40:
                return truncate(ln, 80)
        return fallback
