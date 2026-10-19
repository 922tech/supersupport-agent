"""End-of-turn answer judge (structured approve/reject + improvements)."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from harness.llm import OpenRouterChatFactory
from harness.prompts import JUDGE_PROMPT

logger = logging.getLogger(__name__)


class JudgeVerdict(BaseModel):
    """Structured judge output."""

    approved: bool = Field(description="True if the draft answer is good enough to speak.")
    reason: str = Field(
        description="One short sentence explaining the approve/reject decision."
    )
    improvements: list[str] = Field(
        default_factory=list,
        description="Concrete improvement suggestions when not approved; empty if approved.",
    )


class AnswerJudge:
    def __init__(self, llm_factory: OpenRouterChatFactory | None = None) -> None:
        self._factory = llm_factory or OpenRouterChatFactory()

    def evaluate(
        self,
        *,
        user_text: str,
        draft_reply: str,
        config: RunnableConfig | None = None,
    ) -> JudgeVerdict:
        prompt = (JUDGE_PROMPT or "").strip()
        if not prompt:
            # Not configured yet — pass through so wiring can be verified.
            return JudgeVerdict(
                approved=True,
                reason="Judge prompt empty; skipped.",
                improvements=[],
            )

        llm = self._factory.create_judge().with_structured_output(JudgeVerdict)
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(
                content=(
                    f"User message:\n{user_text}\n\n"
                    f"Draft agent answer:\n{draft_reply}\n"
                )
            ),
        ]
        try:
            result = llm.invoke(messages, config=config)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Judge failed, approving by default: %s", exc)
            return JudgeVerdict(
                approved=True,
                reason=f"Judge error; passed through ({exc})",
                improvements=[],
            )

        if isinstance(result, JudgeVerdict):
            return result
        if isinstance(result, dict):
            return JudgeVerdict.model_validate(result)
        return JudgeVerdict(approved=True, reason="Unexpected judge payload", improvements=[])
