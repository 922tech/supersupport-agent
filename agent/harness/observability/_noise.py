"""Shared filters for LangGraph / LangChain plumbing span names."""

from __future__ import annotations

_NOISY_CHAIN_NAMES = frozenset(
    {
        "__start__",
        "__end__",
        "ChannelWrite",
        "ChannelRead",
        "Branch",
        "RunnableSequence",
        "RunnableParallel",
        "RunnableLambda",
        "RunnableAssign",
        "RunnablePassthrough",
        "_route",
        "LangGraph",
    }
)


def is_noisy_chain_name(name: str) -> bool:
    n = (name or "").strip()
    if not n:
        return True
    if n in _NOISY_CHAIN_NAMES:
        return True
    if n.startswith("Channel") or n.startswith("_"):
        return True
    if n.startswith("[") and n.endswith("]"):
        return True
    return False
