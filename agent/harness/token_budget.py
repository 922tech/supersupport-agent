from __future__ import annotations

from harness.utils import num_tokens_from_string, truncate


class TokenBudget:
    """Token budgeting via tiktoken (harness.utils)."""

    @staticmethod
    def estimate(text: str) -> int:
        return num_tokens_from_string(text)

    @staticmethod
    def truncate_to(text: str, max_tokens: int) -> str:
        return truncate(text or "", max_tokens)
