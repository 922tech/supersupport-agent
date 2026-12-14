"""Per-turn ephemeral attachments: stub + url only, no binary."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from harness.attachments import (
    TurnAttachment,
    format_attachment_stubs,
    merge_user_text_with_attachments,
    normalize_attachments,
)
from harness.session import HarnessSession
from harness.turn import TurnService
from tests.fake_graph import FakeSupportAgentGraph
from tests.fakes import (
    InMemoryCheckpointRepository,
    InMemoryHistoryRepository,
    InMemorySessionConfigRepository,
    InMemorySessionMemory,
)


def _hs() -> HarnessSession:
    return HarnessSession(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        ltm=None,
        checkpoint=InMemoryCheckpointRepository(),
        session_configs=InMemorySessionConfigRepository(),
    )


def test_stub_includes_url_and_meta():
    att = TurnAttachment(
        type="image",
        name='shot "1".png',
        mime="image/png",
        url="https://cdn.example/a.png",
        key="uploads/sess/a.png",
        id="att_1",
        size=10,
    )
    line = att.stub_line()
    assert line.startswith("[attachment ")
    assert 'name="shot \'1\'.png"' in line
    assert "url=https://cdn.example/a.png" in line
    assert "key=uploads/sess/a.png" in line
    assert "id=att_1" in line
    assert "size=10" in line
    assert "base64" not in line.lower()


def test_url_must_be_http():
    with pytest.raises(ValidationError):
        TurnAttachment(url="ftp://x/a")
    with pytest.raises(ValidationError):
        TurnAttachment(url="not-a-url")


def test_merge_appends_stubs():
    atts = normalize_attachments(
        [{"type": "file", "name": "a.pdf", "url": "https://cdn.example/a.pdf"}]
    )
    merged = merge_user_text_with_attachments("hello", atts)
    assert merged.startswith("hello\n\n[attachment")
    assert merge_user_text_with_attachments("", atts).startswith("[attachment")
    assert merge_user_text_with_attachments("hello", []) == "hello"


def test_extra_binary_fields_ignored():
    att = TurnAttachment.model_validate(
        {
            "type": "file",
            "name": "x.bin",
            "url": "https://cdn.example/x.bin",
            "data": "QUJD",
            "content_base64": "QUJD",
        }
    )
    public = att.to_public_dict()
    assert "data" not in public
    assert "content_base64" not in public
    assert "QUJD" not in format_attachment_stubs([att])


def test_handle_attachment_only_persists_stub_not_bytes():
    hs = _hs()
    hs.create_session(session_id="s-att", system_prompt="sys", mcp_servers={})
    graph = FakeSupportAgentGraph()
    seen: list[str] = []

    orig = graph.run

    def _run(session_id, user_text, **kwargs):
        seen.append(user_text)
        return orig(session_id, user_text, **kwargs)

    graph.run = _run  # type: ignore[method-assign]
    svc = TurnService(session=hs, graph=graph)
    result = svc.handle(
        "",
        "s-att",
        attachments=[
            {
                "type": "image",
                "name": "a.png",
                "url": "https://cdn.example/a.png",
            }
        ],
    )
    assert result.reply
    assert seen
    assert "https://cdn.example/a.png" in seen[0]
    assert "[attachment" in seen[0]
    assert "QUJD" not in seen[0]
    assert b"PNG" not in seen[0].encode()
