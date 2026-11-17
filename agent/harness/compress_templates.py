"""Per-session compression templates (summarizer + F4 handoff)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass
class CompressTemplates:
    """Per-session summarizer / F4 prompt templates. Empty field → harness default."""

    preamble: str = ""
    fresh: str = ""
    update: str = ""
    sections: str = ""
    handoff: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "preamble": self.preamble or "",
            "fresh": self.fresh or "",
            "update": self.update or "",
            "sections": self.sections or "",
            "handoff": self.handoff or "",
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> CompressTemplates:
        raw = data if isinstance(data, Mapping) else {}
        return cls(
            preamble=str(raw.get("preamble") or ""),
            fresh=str(raw.get("fresh") or ""),
            update=str(raw.get("update") or ""),
            sections=str(raw.get("sections") or ""),
            handoff=str(raw.get("handoff") or ""),
        )


def validate_compress_templates(templates: CompressTemplates) -> None:
    """Reject non-empty templates that omit required format placeholders."""
    checks = (
        ("fresh", templates.fresh, ("{content}", "{template}")),
        ("update", templates.update, ("{content}", "{template}", "{bounded_prior}")),
        ("sections", templates.sections, ("{summary_budget}",)),
        ("handoff", templates.handoff, ("{summary}",)),
    )
    for name, value, needed in checks:
        text = (value or "").strip()
        if not text:
            continue
        missing = [p for p in needed if p not in text]
        if missing:
            joined = ", ".join(missing)
            raise ValueError(f"compress.{name} missing placeholder(s): {joined}")
