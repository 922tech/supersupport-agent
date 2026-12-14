"""Per-turn chat attachments (OpenAI-style). Ephemeral — stub + URL only, never binary."""

from __future__ import annotations

from typing import Any, Literal, Mapping, Sequence
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


AttachmentType = Literal["file", "image"]


class TurnAttachment(BaseModel):
    """One chat attachment on a turn.

    The harness never downloads or stores bytes. Only the stub (and `url` / `key`
    when the client sent them) is kept in history / context for this turn.
    `key` is an object-store path for a later S3 fetch — not fetched now.
    """

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "examples": [
                {
                    "type": "image",
                    "name": "screenshot.png",
                    "mime": "image/png",
                    "url": "https://cdn.example/shots/abc.png",
                    "key": "uploads/sess_123/shots/abc.png",
                },
                {
                    "type": "file",
                    "name": "invoice.pdf",
                    "mime": "application/pdf",
                    "url": "https://cdn.example/docs/invoice.pdf",
                    "key": "uploads/sess_123/docs/invoice.pdf",
                    "id": "att_01",
                    "size": 20480,
                },
                {
                    "type": "file",
                    "name": "notes.txt",
                    "mime": "text/plain",
                },
            ]
        },
    )

    type: AttachmentType = Field(
        default="file",
        description="Attachment kind. `image` vs `file` is a hint for clients/models.",
        examples=["file", "image"],
    )
    name: str = Field(
        default="",
        description="Original filename if known (display / stub only).",
        examples=["screenshot.png", "invoice.pdf"],
    )
    mime: str | None = Field(
        default=None,
        description="MIME type if known (e.g. `image/png`, `application/pdf`).",
        examples=["image/png", "application/pdf"],
    )
    url: str | None = Field(
        default=None,
        description=(
            "Optional http(s) URL supplied by the caller. Stored on the stub only; "
            "harness does not fetch or persist the binary."
        ),
        examples=["https://cdn.example/shots/abc.png"],
    )
    key: str | None = Field(
        default=None,
        description=(
            "Optional object-store key (e.g. S3 object key / path). Recorded on the "
            "stub for a later download; harness does not fetch or store the binary now."
        ),
        examples=["uploads/sess_123/shots/abc.png"],
    )
    id: str | None = Field(
        default=None,
        description="Optional client correlation id (not a harness-stored asset id).",
        examples=["att_01"],
    )
    size: int | None = Field(
        default=None,
        ge=0,
        description="Optional byte size hint from the client (not verified).",
        examples=[20480],
    )

    @field_validator("name", "mime", "id", "key", mode="before")
    @classmethod
    def _strip_optional_str(cls, v: Any) -> Any:
        if v is None:
            return v
        s = str(v).strip()
        return s

    @field_validator("url", mode="before")
    @classmethod
    def _normalize_url(cls, v: Any) -> Any:
        if v is None:
            return None
        s = str(v).strip()
        if not s:
            return None
        return s

    @model_validator(mode="after")
    def _validate_url_scheme(self) -> TurnAttachment:
        if self.url is None:
            return self
        parsed = urlparse(self.url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("attachment.url must be an http(s) URL with a host")
        return self

    def stub_line(self) -> str:
        """Single-line history/context stub (no binary)."""
        parts: list[str] = [f"type={self.type}"]
        name = (self.name or "").strip()
        if name:
            safe = name.replace('"', "'")
            parts.append(f'name="{safe}"')
        mime = (self.mime or "").strip()
        if mime:
            parts.append(f"mime={mime}")
        if self.url:
            parts.append(f"url={self.url}")
        if self.key:
            parts.append(f"key={self.key}")
        if self.id:
            parts.append(f"id={self.id}")
        if self.size is not None:
            parts.append(f"size={int(self.size)}")
        return "[attachment " + " ".join(parts) + "]"

    def to_public_dict(self) -> dict[str, Any]:
        """Metadata dict safe to echo (still no bytes)."""
        out: dict[str, Any] = {"type": self.type}
        if self.name:
            out["name"] = self.name
        if self.mime:
            out["mime"] = self.mime
        if self.url:
            out["url"] = self.url
        if self.key:
            out["key"] = self.key
        if self.id:
            out["id"] = self.id
        if self.size is not None:
            out["size"] = int(self.size)
        return out


def normalize_attachments(
    value: Sequence[TurnAttachment | Mapping[str, Any]] | None,
) -> list[TurnAttachment]:
    if value is None:
        return []
    out: list[TurnAttachment] = []
    for i, item in enumerate(value):
        if isinstance(item, TurnAttachment):
            out.append(item)
            continue
        if isinstance(item, Mapping):
            try:
                out.append(TurnAttachment.model_validate(dict(item)))
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"attachments[{i}]: {exc}") from exc
            continue
        raise ValueError(f"attachments[{i}] must be an object")
    return out


def format_attachment_stubs(attachments: Sequence[TurnAttachment]) -> str:
    lines = [a.stub_line() for a in attachments]
    return "\n".join(lines)


def merge_user_text_with_attachments(
    text: str,
    attachments: Sequence[TurnAttachment] | None,
) -> str:
    """Append attachment stubs under the user utterance for history + context."""
    body = (text or "").strip()
    atts = list(attachments or [])
    if not atts:
        return body
    stubs = format_attachment_stubs(atts)
    if not body:
        return stubs
    return f"{body}\n\n{stubs}"
