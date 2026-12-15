"""Deterministic graph stub for turn / HITL e2e tests."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from harness.enums import CheckpointStatus
from harness.hitl import PendingConfirmation, ToolCategory


class FakeSupportAgentGraph:
    """Minimal stand-in for SupportAgentGraph.run / continue_after_tool_result."""

    def __init__(self) -> None:
        self.mode: str = "complete"  # complete | pause
        self.last_tool_message: ToolMessage | None = None
        self.run_calls = 0
        self.continue_calls = 0
        self._pending: PendingConfirmation | None = None
        # When set, continue_after_tool_result pauses with this pending once.
        self._pause_on_continue: PendingConfirmation | None = None

    def ensure_ready(self) -> None:
        return

    def set_pause(
        self,
        *,
        server: str = "intro-calls",
        tool_name: str = "book_slot",
        arguments: dict[str, Any] | None = None,
        category: ToolCategory = ToolCategory.WRITE,
    ) -> PendingConfirmation:
        self.mode = "pause"
        self._pending = PendingConfirmation.create(
            server=server,
            tool_name=tool_name,
            arguments=arguments or {"when": "tomorrow"},
            category=category,
            tool_call_id="call_test_1",
            call_id="call_test_1",
        )
        return self._pending

    def set_complete(self) -> None:
        self.mode = "complete"
        self._pending = None
        self._pause_on_continue = None

    def set_pause_on_continue(
        self,
        *,
        server: str = "intro-calls",
        tool_name: str = "cancel_slot",
        arguments: dict[str, Any] | None = None,
        category: ToolCategory = ToolCategory.WRITE,
    ) -> PendingConfirmation:
        """Next continue_after_tool_result returns awaiting_confirmation."""
        self._pause_on_continue = PendingConfirmation.create(
            server=server,
            tool_name=tool_name,
            arguments=arguments or {"id": "x"},
            category=category,
            tool_call_id="call_test_2",
            call_id="call_test_2",
        )
        return self._pause_on_continue

    def run(
        self,
        session_id: str,
        user_text: str,
        *,
        user_id: str = "",
        max_llm_calls: int | None = None,
        obs_config: dict | None = None,
    ) -> tuple[str, dict[str, Any]]:
        _ = max_llm_calls, obs_config
        self.run_calls += 1
        if self.mode == "pause" and self._pending is not None:
            pending = self._pending
            ai = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": pending.tool_call_id,
                        "name": "call_mcp_tool",
                        "args": {
                            "server": pending.server,
                            "tool_name": pending.tool_name,
                            "arguments_json": "{}",
                        },
                    }
                ],
            )
            return "", {
                "session_id": session_id,
                "user_id": user_id,
                "user_text": user_text,
                "reply": "",
                "status": CheckpointStatus.AWAITING_CONFIRMATION,
                "confirmation_id": pending.confirmation_id,
                "pending": pending.to_dict(),
                "messages": [ai],
            }
        return "Hello from harness.", {
            "session_id": session_id,
            "user_id": user_id,
            "user_text": user_text,
            "reply": "Hello from harness.",
            "status": CheckpointStatus.COMPLETE,
            "messages": [AIMessage(content="Hello from harness.")],
        }

    def continue_after_tool_result(
        self,
        *,
        session_id: str,
        user_text: str,
        user_id: str,
        turn_modules: dict[str, Any],
        messages: list[Any],
        tool_message: ToolMessage,
    ) -> tuple[str, dict[str, Any]]:
        _ = turn_modules
        self.continue_calls += 1
        self.last_tool_message = tool_message
        trail = list(messages or []) + [tool_message]
        if self._pause_on_continue is not None:
            pending = self._pause_on_continue
            self._pause_on_continue = None
            ai = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": pending.tool_call_id,
                        "name": "call_mcp_tool",
                        "args": {
                            "server": pending.server,
                            "tool_name": pending.tool_name,
                            "arguments_json": "{}",
                        },
                    }
                ],
            )
            return "", {
                "session_id": session_id,
                "user_id": user_id,
                "user_text": user_text,
                "reply": "",
                "status": CheckpointStatus.AWAITING_CONFIRMATION,
                "confirmation_id": pending.confirmation_id,
                "pending": pending.to_dict(),
                "messages": trail + [ai],
            }
        reply = "Booked — you're all set."
        return reply, {
            "session_id": session_id,
            "user_id": user_id,
            "user_text": user_text,
            "reply": reply,
            "status": CheckpointStatus.COMPLETE,
            "messages": trail + [AIMessage(content=reply)],
        }
