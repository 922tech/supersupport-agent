"""Per-turn LLM usage + context-window fill + gateway cost metadata.

API input/output tokens come from OpenRouter/OpenAI ``usage`` on stream chunks
when ``stream_usage=True``. Cost / cost breakdown are passed through from the
LLM gateway usage payload when present. Context fill uses tiktoken against
``budget_total``.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any

from harness.config import get_settings
from harness.token_budget import TokenBudget


@dataclass
class UsageSnapshot:
    input_tokens: int = 0
    output_tokens: int = 0
    context_used: int = 0
    context_budget: int = 0
    cost: float = 0.0
    cost_breakdown: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return int(self.input_tokens) + int(self.output_tokens)

    @property
    def fill(self) -> float:
        budget = int(self.context_budget or 0)
        if budget <= 0:
            return 0.0
        return min(1.0, float(self.context_used) / float(budget))

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "input_tokens": int(self.input_tokens),
            "output_tokens": int(self.output_tokens),
            "total_tokens": int(self.total_tokens),
            "context_used": int(self.context_used),
            "context_budget": int(self.context_budget),
            "fill": round(self.fill, 4),
        }
        breakdown = [
            x for x in (self.cost_breakdown or []) if isinstance(x, dict)
        ]
        cost_val = _coerce_cost_number(self.cost) or 0.0
        if cost_val or breakdown:
            out["cost"] = float(cost_val)
            out["cost_breakdown"] = breakdown
        return out


@dataclass
class TurnUsageMeter:
    """Accumulates API usage across ReAct rounds in one turn."""

    input_tokens: int = 0
    output_tokens: int = 0
    context_used: int = 0
    context_budget: int = field(
        default_factory=lambda: int(get_settings().budget_total)
    )
    cost: float = 0.0
    cost_breakdown: list[dict[str, Any]] = field(default_factory=list)

    def add_api_usage(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost: float = 0.0,
        cost_entry: dict[str, Any] | None = None,
    ) -> None:
        try:
            self.input_tokens += max(0, int(input_tokens or 0))
        except (TypeError, ValueError):
            pass
        try:
            self.output_tokens += max(0, int(output_tokens or 0))
        except (TypeError, ValueError):
            pass
        try:
            c = _coerce_cost_number(cost)
            if c:
                self.cost += float(c)
        except Exception:  # noqa: BLE001
            pass
        if isinstance(cost_entry, dict) and cost_entry:
            try:
                safe = _jsonish(cost_entry)
                if isinstance(safe, dict) and safe:
                    self.cost_breakdown.append(safe)
            except Exception:  # noqa: BLE001
                pass

    def set_context(self, used: int, budget: int | None = None) -> None:
        self.context_used = max(0, int(used or 0))
        if budget is not None:
            self.context_budget = max(1, int(budget))

    def snapshot(self) -> UsageSnapshot:
        return UsageSnapshot(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            context_used=self.context_used,
            context_budget=self.context_budget,
            cost=float(self.cost or 0.0),
            cost_breakdown=list(self.cost_breakdown),
        )


_turn_usage: ContextVar[TurnUsageMeter | None] = ContextVar(
    "turn_usage_meter", default=None
)


def get_turn_usage() -> TurnUsageMeter | None:
    return _turn_usage.get()


def bind_turn_usage(meter: TurnUsageMeter | None = None) -> Token:
    return _turn_usage.set(meter if meter is not None else TurnUsageMeter())


def reset_turn_usage(token: Token) -> None:
    _turn_usage.reset(token)


def parse_usage_from_message(msg: Any) -> tuple[int, int]:
    """Return (input_tokens, output_tokens) from a LangChain message/chunk."""
    if msg is None:
        return 0, 0

    meta = getattr(msg, "usage_metadata", None)
    if isinstance(meta, dict):
        inp = meta.get("input_tokens")
        out = meta.get("output_tokens")
        if inp is None and out is None:
            # some shapes use prompt/completion
            inp = meta.get("prompt_tokens") or meta.get("input")
            out = meta.get("completion_tokens") or meta.get("output")
        if inp is not None or out is not None:
            return int(inp or 0), int(out or 0)
    # UsageMetadata object
    if meta is not None and not isinstance(meta, dict):
        inp = getattr(meta, "input_tokens", None)
        out = getattr(meta, "output_tokens", None)
        if inp is not None or out is not None:
            return int(inp or 0), int(out or 0)

    rm = getattr(msg, "response_metadata", None) or {}
    if isinstance(rm, dict):
        tu = rm.get("token_usage") or rm.get("usage") or {}
        if isinstance(tu, dict):
            inp = tu.get("prompt_tokens", tu.get("input_tokens", 0))
            out = tu.get("completion_tokens", tu.get("output_tokens", 0))
            return int(inp or 0), int(out or 0)
    return 0, 0


_COST_KEYS = frozenset(
    {
        "cost",
        "total_cost",
        "cost_details",
        "upstream_inference_cost",
        "usage_cost",
    }
)


def _jsonish(value: Any, *, depth: int = 0) -> Any:
    """Coerce provider metadata into JSON-safe values; never raise."""
    if depth > 4:
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            try:
                out[str(key)] = _jsonish(item, depth=depth + 1)
            except Exception:  # noqa: BLE001
                out[str(key)] = str(item)
        return out
    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        for item in value:
            try:
                items.append(_jsonish(item, depth=depth + 1))
            except Exception:  # noqa: BLE001
                items.append(str(item))
        return items
    # Objects / Decimal / etc. — stringify rather than fail serialization later.
    try:
        if hasattr(value, "item"):
            return _jsonish(value.item(), depth=depth + 1)
    except Exception:  # noqa: BLE001
        pass
    return str(value)


def _coerce_cost_number(raw: Any) -> float | None:
    """Best-effort numeric cost. Returns None when shape is unknown/unusable."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        if val != val:  # NaN
            return None
        return val
    if isinstance(raw, str):
        text = raw.strip().replace(",", "")
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    if isinstance(raw, dict):
        for key in (
            "cost",
            "total_cost",
            "amount",
            "total",
            "value",
            "upstream_inference_cost",
        ):
            if key in raw:
                got = _coerce_cost_number(raw.get(key))
                if got is not None:
                    return got
        return None
    if isinstance(raw, (list, tuple)) and raw:
        return _coerce_cost_number(raw[0])
    try:
        if hasattr(raw, "item"):
            return _coerce_cost_number(raw.item())
    except Exception:  # noqa: BLE001
        return None
    return None


def _usage_blob_from_message(msg: Any) -> dict[str, Any]:
    """Best-effort raw usage dict from LangChain message metadata."""
    if msg is None:
        return {}
    try:
        blob: dict[str, Any] = {}
        meta = getattr(msg, "usage_metadata", None)
        if isinstance(meta, dict) and meta:
            blob.update(meta)
        elif meta is not None and not isinstance(meta, dict):
            for key in (
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "input_token_details",
                "output_token_details",
                "cost",
                "cost_details",
            ):
                val = getattr(meta, key, None)
                if val is not None:
                    blob[key] = val
        rm = getattr(msg, "response_metadata", None) or {}
        if isinstance(rm, dict):
            tu = rm.get("token_usage") or rm.get("usage") or {}
            if isinstance(tu, dict):
                # Prefer provider usage for cost keys; keep token fields already set.
                for key, val in tu.items():
                    if key in _COST_KEYS or key not in blob:
                        if val is not None:
                            blob[key] = val
            # Some gateways put cost beside token_usage on response_metadata.
            for key in _COST_KEYS:
                if key in rm and rm.get(key) is not None and key not in blob:
                    blob[key] = rm.get(key)
        return blob
    except Exception:  # noqa: BLE001
        return {}


def _has_cost_signal(blob: dict[str, Any]) -> bool:
    return any(key in blob and blob.get(key) is not None for key in _COST_KEYS)


def parse_cost_from_message(msg: Any) -> tuple[float, dict[str, Any] | None]:
    """Return (cost, cost-related blob) when a provider sent cost metadata.

    Providers differ wildly (OpenRouter ``cost``, nested ``cost_details``,
    no cost at all on OpenAI, odd string/object shapes). Never raises; returns
    ``(0.0, None)`` when cost is absent or unusable so token metering stays safe.
    """
    try:
        blob = _usage_blob_from_message(msg)
        if not blob or not _has_cost_signal(blob):
            return 0.0, None

        cost = _coerce_cost_number(blob.get("cost"))
        if cost is None:
            cost = _coerce_cost_number(blob.get("total_cost"))
        if cost is None:
            cost = _coerce_cost_number(blob.get("cost_details"))
        if cost is None:
            cost = 0.0

        # Keep only cost-ish fields + light token context for breakdown.
        keep_keys = set(_COST_KEYS) | {
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "input_tokens",
            "output_tokens",
            "model",
            "model_name",
        }
        entry_raw = {
            k: v for k, v in blob.items() if k in keep_keys and v is not None
        }
        entry = _jsonish(entry_raw)
        if not isinstance(entry, dict) or not entry:
            return float(cost or 0.0), None
        return float(cost or 0.0), entry
    except Exception:  # noqa: BLE001
        return 0.0, None


def estimate_message_tokens(messages: list[Any]) -> int:
    """Rough tiktoken size of messages about to be sent (context fill)."""
    total = 0
    for msg in messages or []:
        content = getattr(msg, "content", None)
        if isinstance(content, str):
            total += TokenBudget.estimate(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    total += TokenBudget.estimate(str(part.get("text") or ""))
                elif isinstance(part, str):
                    total += TokenBudget.estimate(part)
        else:
            # tool_calls etc.
            tcs = getattr(msg, "tool_calls", None) or []
            if tcs:
                total += TokenBudget.estimate(str(tcs))
            elif content is not None:
                total += TokenBudget.estimate(str(content))
    return total


def record_and_emit_usage(
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    context_used: int | None = None,
    context_budget: int | None = None,
    cost: float = 0.0,
    cost_entry: dict[str, Any] | None = None,
) -> UsageSnapshot | None:
    """Update the bound meter and push a usage event to the host."""
    from harness.runtime import emit_usage

    try:
        meter = get_turn_usage()
        if meter is None:
            meter = TurnUsageMeter()
            _turn_usage.set(meter)
        # Cost is optional/provider-specific — never gate token metering on it.
        has_cost = False
        try:
            has_cost = bool(_coerce_cost_number(cost)) or bool(cost_entry)
        except Exception:  # noqa: BLE001
            has_cost = bool(cost_entry)
        if input_tokens or output_tokens or has_cost:
            meter.add_api_usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost=cost,
                cost_entry=cost_entry if isinstance(cost_entry, dict) else None,
            )
        if context_used is not None:
            meter.set_context(context_used, context_budget)
        snap = meter.snapshot()
        payload = snap.as_dict()
        try:
            emit_usage(payload)
        except Exception:  # noqa: BLE001
            # Host callback must not break the turn.
            pass
        return snap
    except Exception:  # noqa: BLE001
        return None


def install_langchain_usage_cost_patch() -> None:
    """Preserve gateway cost on stream chunks without breaking usage merge.

    LangChain maps the trailing ``usage`` SSE object through
    ``_create_usage_metadata`` (token counts only). Putting ``cost`` floats into
    ``usage_metadata`` breaks chunk addition (``Only dict and int values``).
    Instead, copy the raw usage (incl. cost) onto ``response_metadata.usage``
    where ``parse_cost_from_message`` already looks.
    """
    try:
        import langchain_openai.chat_models.base as lc_base
    except Exception:  # noqa: BLE001
        return
    if getattr(lc_base, "_ss_usage_cost_patch", False):
        return

    orig = lc_base.BaseChatOpenAI._convert_chunk_to_generation_chunk

    def _wrapped(self, chunk, default_chunk_class, base_generation_info):  # type: ignore[no-untyped-def]
        generation_chunk = orig(self, chunk, default_chunk_class, base_generation_info)
        if generation_chunk is None or not isinstance(chunk, dict):
            return generation_chunk
        token_usage = chunk.get("usage")
        if not isinstance(token_usage, dict):
            return generation_chunk
        if not any(k in token_usage and token_usage.get(k) is not None for k in _COST_KEYS):
            return generation_chunk
        try:
            msg = generation_chunk.message
            rm = dict(getattr(msg, "response_metadata", None) or {})
            # Keep full provider usage blob for cost parsing; tokens stay in usage_metadata.
            existing = rm.get("usage") if isinstance(rm.get("usage"), dict) else {}
            merged = {**existing, **token_usage}
            rm["usage"] = merged
            for key in _COST_KEYS:
                if key in token_usage and token_usage.get(key) is not None:
                    rm.setdefault(key, token_usage.get(key))
            msg.response_metadata = rm
        except Exception:  # noqa: BLE001
            return generation_chunk
        return generation_chunk

    lc_base.BaseChatOpenAI._convert_chunk_to_generation_chunk = _wrapped  # type: ignore[assignment]
    lc_base._ss_usage_cost_patch = True


install_langchain_usage_cost_patch()
