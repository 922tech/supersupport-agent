from __future__ import annotations

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """LangGraph state: turn I/O + modular session context + tool-loop messages."""

    # Turn I/O (required on invoke)
    session_id: str
    user_text: str
    reply: str

    # Judge retry hints (tool-enabled SuperSupport rounds)
    judge_feedback: str
    previous_draft: str

    # Context modules (filled by ContextManager.build)
    system: str
    user_md: str
    agent_md: str
    ltm: str
    start_turns: str
    compressed: str
    middle_turns: str
    tail_turns: str
    datetime_line: str
    was_compressed: bool

    # Working LLM / tool-loop transcript
    messages: Annotated[list, add_messages]
