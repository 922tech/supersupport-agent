"""Context middle-window compression (floor F4).

``ContextManager.build`` owns history windowing and the other floors.
This module owns everything about turning *dropped* middle turns into the
durable F4 compressed note and injecting that note into the main prompt.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from harness.compress_templates import CompressTemplates
from harness.config import Settings, get_settings
from harness.observability import observe_context_summary
from harness.prompts import (
    COMPRESS_FRESH,
    COMPRESS_HANDOFF,
    COMPRESS_PREAMBLE,
    COMPRESS_SAFETY,
    COMPRESS_SECTIONS,
    COMPRESS_UPDATE,
)
from harness.repos.history import HistoryMessage
from harness.token_budget import TokenBudget

logger = logging.getLogger(__name__)

COMPRESS_TIMEOUT_S = 10
STUB_BODY_CHARS = 400
HANDOFF_BUDGET_FLOOR = 200


@dataclass(frozen=True)
class PriorCompressed:
    """Last durable F4 note (+ checkpoint identity for the in-process cache).

    ``through`` is ``compressed_through`` from the last accepted fold (max
    ``turn_index`` covered by that note) — audit/resume only, not a merge cursor.
    """

    text: str = ""
    through: int = -1
    seen_turn_index: int = -1
    seen_checkpoint_id: str = ""
    was_compressed: bool = False


@dataclass(frozen=True)
class MiddleFold:
    """Result of folding an overflowing middle window into F4."""

    compressed: str
    compressed_through: int
    middle_groups: list[list[HistoryMessage]]


class ContextSummarizer:
    """Produce and maintain the F4 compressed-middle note for a session.

    Called from ``ContextManager.build`` each turn. History is split into
    start / middle / tail groups; this class owns what F4 contains.

    Flow (single-shot)
    ------------------
    1. **Resolve prior** (``resolve_prior``) — last F4 from checkpoint or
       in-process cache. Used only to **carry forward** on quiet turns or
       keep on compress failure — never merged into a new summary.
    2. **Budget** (``note_budget``) — soft ``{summary_budget}`` for the aux
       model; the note is not hard-truncated by default.
    3. **Fold** (``fold_middle``) — pack middle turn-groups newest-first
       until ``context_window_budget`` tokens; if all fit, keep prior F4.
       Else drop the overflow (oldest), **replace** F4 by summarizing the
       full dropped set with the fresh prompt only, and keep the packed
       live groups. ``compressed_through`` is the max dropped ``turn_index``
       when accepted (audit/resume). Exact amounts/limits/rules/names/ids
       belong in the **session ledger**, not F4.
    4. **Summarize** (``summarize``) — stub large bodies → fresh + sections →
       timed aux LLM → accept/reject. Update/merge templates are unused on
       this path.
    5. **Remember** (``remember``) — cache the note until search refreshes.
    6. **Inject** (``wrap_handoff``) — handoff wrapper for the main agent;
       never shed under ``budget_total``.

    F4 is an **artifact / task sketch** (ids, form name|version|status|ref=,
    decisions, blockers) — not a chat transcript and not a place for schema
    bodies (reload via ``search_session ref=<turn_id>``).

    Session knobs: ``CompressTemplates`` (preamble / fresh / update /
    sections / handoff) and ``compress_prompt``; empty → ``prompts.py``
    defaults. Safety lines always prepend the summarizer system prompt.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        """Bind settings and an empty per-session F4 cache."""
        self._settings = settings or get_settings()
        # session_id → (text, through, seen_turn_index, seen_checkpoint_id)
        self._cache: dict[str, tuple[str, int, int, str]] = {}

    # --- prior / cache -------------------------------------------------

    def resolve_prior(
        self, session_id: str, snap: dict[str, Any] | None
    ) -> PriorCompressed:
        """Load the last F4 note for this session.

        ``snap`` is the latest checkpoint row (or ``None``). Prefer the
        in-process cache when search has not refreshed yet: empty snap,
        older ``turn_index``, or same checkpoint id as the last write.
        ``through`` is ``compressed_through`` from that note (``-1`` if none).
        """
        text = ""
        through = -1
        seen_turn = -1
        seen_id = ""
        was = False
        if snap is not None:
            was = bool(snap.get("was_compressed"))
            text = str(snap.get("compressed") or "")
            if snap.get("compressed_through") is None or snap.get(
                "compressed_through"
            ) == "":
                through = -1
            else:
                try:
                    through = int(snap.get("compressed_through"))
                except (TypeError, ValueError):
                    through = -1
            try:
                seen_turn = int(snap.get("turn_index") or -1)
            except (TypeError, ValueError):
                seen_turn = -1
            seen_id = str(snap.get("checkpoint_id") or "")

        cached = self._cache.get(session_id)
        if cached is not None:
            c_text, c_through, c_turn, c_id = cached
            use_cache = False
            if snap is None:
                use_cache = bool(c_text.strip())
            elif seen_turn < c_turn:
                use_cache = True
            elif seen_turn == c_turn and seen_id == c_id:
                use_cache = True
            if use_cache and c_text.strip():
                text = c_text
                through = c_through

        return PriorCompressed(
            text=text,
            through=through,
            seen_turn_index=seen_turn,
            seen_checkpoint_id=seen_id,
            was_compressed=was,
        )

    def remember(
        self,
        session_id: str,
        *,
        compressed: str,
        through: int,
        seen_turn_index: int,
        seen_checkpoint_id: str,
    ) -> None:
        """Store this turn's F4 note so the next ``resolve_prior`` can see it.

        ``through`` is ``compressed_through`` for the note. ``seen_*`` identify
        the checkpoint snapshot we just used, so a stale search hit does not
        overwrite a newer in-process write.
        """
        self._cache[session_id] = (
            compressed,
            int(through),
            seen_turn_index,
            seen_checkpoint_id,
        )

    # --- budget / handoff ----------------------------------------------

    def note_budget(self, templates: CompressTemplates | None = None) -> int:
        """Soft token target for the F4 note (handoff wrapper subtracted).

        Passed to the aux model as ``{summary_budget}``. The note itself is
        not hard-truncated to this value.
        """
        templates = templates or CompressTemplates()
        handoff = self.handoff_template(templates)
        overhead = TokenBudget.estimate(handoff.format(summary=""))
        return max(
            HANDOFF_BUDGET_FLOOR,
            int(self._settings.budget_compressed) - overhead,
        )

    @staticmethod
    def handoff_template(templates: CompressTemplates | None = None) -> str:
        """Session handoff wrapper, or ``COMPRESS_HANDOFF`` if unset."""
        templates = templates or CompressTemplates()
        return (templates.handoff or "").strip() or COMPRESS_HANDOFF

    def wrap_handoff(
        self, note: str, templates: CompressTemplates | None = None
    ) -> str:
        """Wrap ``note`` for the main agent as floor F4 (empty note → empty)."""
        note = (note or "").strip()
        if not note:
            return ""
        handoff = self.handoff_template(templates)
        try:
            return handoff.format(summary=note)
        except Exception:  # noqa: BLE001
            return COMPRESS_HANDOFF.format(summary=note)

    def wrapped_for_budget(
        self, note: str, templates: CompressTemplates | None = None
    ) -> str:
        """Same as ``wrap_handoff``; used when measuring ``budget_total``."""
        return self.wrap_handoff(note, templates)

    # --- fold middle window --------------------------------------------

    @classmethod
    def group_token_cost(cls, group: list[HistoryMessage]) -> int:
        """Approx tokens for one live middle turn-group (stubbed bodies)."""
        return TokenBudget.estimate(cls.extract_groups_text([group]))

    def fold_middle(
        self,
        middle_g: list[list[HistoryMessage]],
        *,
        context_window_budget: int,
        prior: PriorCompressed,
        templates: CompressTemplates | None = None,
        policy: str = "",
        summarize=None,
        session_id: str = "",
    ) -> MiddleFold:
        """Carry forward or single-shot replace F4 from dropped middle groups.

        Pack middle groups newest→oldest while ``context_window_budget``
        allows (each group is atomic). If everything fits, return the prior
        note unchanged. Otherwise summarize the **full** dropped (oldest)
        set with no prior merge and keep the packed live groups.
        ``summarize`` may be injected (tests); default is ``self.summarize``.
        """
        templates = templates or CompressTemplates()
        budget = self.note_budget(templates)
        prior_text = prior.text
        prior_through = prior.through
        summarize_fn = summarize or self.summarize

        token_budget = max(0, int(context_window_budget or 0))
        kept_rev: list[list[HistoryMessage]] = []
        used = 0
        for group in reversed(middle_g):
            cost = self.group_token_cost(group)
            if kept_rev and used + cost > token_budget:
                break
            # Always keep at least the newest group when middle is non-empty,
            # even if it alone exceeds the budget (groups are atomic).
            kept_rev.append(group)
            used += cost
        kept = list(reversed(kept_rev))
        drop_count = len(middle_g) - len(kept)
        if drop_count <= 0:
            return MiddleFold(
                compressed=prior_text,
                compressed_through=prior_through,
                middle_groups=middle_g,
            )

        dropped = middle_g[:drop_count]
        if not dropped:
            return MiddleFold(
                compressed=prior_text,
                compressed_through=prior_through,
                middle_groups=kept,
            )

        from harness.i18n import t_turn
        from harness.runtime import emit_status

        emit_status(t_turn("status_compressing"))
        note, advanced = summarize_fn(
            dropped,
            templates=templates,
            policy=policy,
            prior_compressed="",  # single-shot: never merge prior into F4
            on_failure_keep=prior_text,  # timeout/reject must not wipe F4
            summary_budget=budget,
            session_id=session_id,
        )
        compressed = (note or "").strip() if advanced else (prior_text or "")
        if advanced and not compressed:
            compressed = prior_text or ""
            advanced = False
        through = (
            max(self._group_end(g) for g in dropped) if advanced else prior_through
        )
        return MiddleFold(
            compressed=compressed if advanced else prior_text,
            compressed_through=through,
            middle_groups=kept,
        )

    @staticmethod
    def _group_end(group: list[HistoryMessage]) -> int:
        """Highest ``turn_index`` in a turn-group (``-1`` if empty)."""
        return max((m.turn_index for m in group), default=-1)

    # --- stub / extract / accept ---------------------------------------

    @staticmethod
    def stub_body(
        role: str, content: str, *, turn_id: str, tool_name: str = ""
    ) -> str:
        """Replace large tool/JSON-DSL bodies with a ``ref=<turn_id>`` stub."""
        body = content or ""
        stripped = body.lstrip()
        looks_structured = stripped.startswith(("{", "[", "```"))
        if len(body) > STUB_BODY_CHARS and (role == "tool" or looks_structured):
            label = tool_name or role
            ref = turn_id or "?"
            return (
                f"{label}: ref={ref} "
                f"[structured body omitted chars={len(body)}]"
            )
        return body

    @classmethod
    def extract_groups_text(cls, groups: list[list[HistoryMessage]]) -> str:
        """Flatten turn-groups to stubbed text for the aux summarizer."""
        lines: list[str] = []
        for group in groups:
            for m in group:
                if m.role in ("user", "assistant") and not m.tool_calls_json:
                    stub = cls.stub_body(
                        m.role, m.content or "", turn_id=m.turn_id or ""
                    )
                    lines.append(f"{m.role.upper()}: {stub}")
                elif m.role == "assistant" and m.tool_calls_json:
                    stub = cls.stub_body(
                        "assistant", m.content or "", turn_id=m.turn_id or ""
                    )
                    lines.append(f"ASSISTANT: (called tools) {stub}".strip())
                elif m.role == "tool":
                    raw = m.content or ""
                    if len(raw) > STUB_BODY_CHARS:
                        lines.append(
                            f"TOOL({m.tool_name or '?'}): ref={m.turn_id} "
                            f"[structured body omitted chars={len(raw)}]"
                        )
                    else:
                        lines.append(
                            f"TOOL({m.tool_name or '?'}): ref={m.turn_id}"
                        )
        return "\n".join(lines)

    @classmethod
    def extractive_fallback(cls, groups: list[list[HistoryMessage]]) -> str:
        """First 2000 chars of stubbed groups when the LLM is unusable."""
        return cls.extract_groups_text(groups)[:2000]

    @staticmethod
    def strip_think(text: str) -> str:
        """Drop ``<think>…</think>`` (and a trailing unclosed tag) from LLM output."""
        out = re.sub(
            r"<think>.*?</think>",
            "",
            text or "",
            flags=re.DOTALL | re.IGNORECASE,
        )
        out = re.sub(
            r"<think>.*$",
            "",
            out,
            flags=re.DOTALL | re.IGNORECASE,
        )
        return out.strip()

    @classmethod
    def accept_summary(cls, text: str) -> bool:
        """True if the LLM note is non-empty, not a refusal, and not inlined JSON."""
        body = cls.strip_think(text)
        if not body:
            return False
        low = body.lower()
        if low.startswith(("i can't", "i cannot", "as an ai")):
            return False
        for line in body.splitlines():
            if len(line) > STUB_BODY_CHARS and "{" in line and "}" in line:
                return False
        return True

    # --- LLM summarize -------------------------------------------------

    def summarize(
        self,
        groups: list[list[HistoryMessage]],
        *,
        templates: CompressTemplates | None = None,
        policy: str = "",
        prior_compressed: str = "",
        on_failure_keep: str = "",
        summary_budget: int = 1200,
        prompt: str = "",
        session_id: str = "",
    ) -> tuple[str, bool]:
        """Run the aux LLM on dropped groups and return ``(note, advanced)``.

        Single-shot: when ``prior_compressed`` is empty (default path), use
        the fresh template only. ``advanced`` is True when a new note should
        replace F4. False means the caller should keep the previous note.
        ``prompt`` is an alias for ``policy`` used by older call sites.
        """
        templates = templates or CompressTemplates()
        if not policy and (prompt or "").strip():
            policy = prompt.strip()
        body = self.extract_groups_text(groups)
        prior = (prior_compressed or "").strip()
        if not body.strip():
            return (prior[:2000] if prior else "", False if prior else True)

        safety = COMPRESS_SAFETY.strip()
        preamble = (templates.preamble or "").strip() or COMPRESS_PREAMBLE.strip()
        system = safety + "\n\n" + preamble
        if policy:
            system += "\n\nSession policy:\n" + policy

        # Update path (unused by fold_middle): pass prior untruncated.
        bounded_prior = prior
        sections = (
            (templates.sections or "").strip() or COMPRESS_SECTIONS
        ).format(summary_budget=int(summary_budget))
        if prior:
            wrapper = (templates.update or "").strip() or COMPRESS_UPDATE
            user_content = wrapper.format(
                content=body,
                bounded_prior=bounded_prior,
                template=sections,
                summary_budget=int(summary_budget),
            )
        else:
            wrapper = (templates.fresh or "").strip() or COMPRESS_FRESH
            user_content = wrapper.format(
                content=body,
                bounded_prior="",
                template=sections,
                summary_budget=int(summary_budget),
            )

        def _invoke() -> str:
            from harness.llm import OpenRouterChatFactory

            # Bound the HTTP client too — fut timeout alone cannot cancel the request.
            llm = OpenRouterChatFactory(self._settings).create(
                model=self._settings.openrouter_ltm_model,
                temperature=0.2,
                timeout=float(COMPRESS_TIMEOUT_S),
            )
            with observe_context_summary(session_id=session_id) as obs_cfg:
                messages = [
                    SystemMessage(content=system),
                    HumanMessage(content=user_content),
                ]
                if obs_cfg:
                    try:
                        result = llm.invoke(messages, config=obs_cfg)
                    except TypeError as exc:
                        if "unexpected keyword argument 'config'" not in str(exc):
                            raise
                        result = llm.invoke(messages)
                else:
                    result = llm.invoke(messages)
            content = getattr(result, "content", "") or ""
            if isinstance(content, list):
                content = "".join(
                    p.get("text", "") if isinstance(p, dict) else str(p)
                    for p in content
                )
            return str(content).strip()

        # Do not use `with ThreadPoolExecutor`: on timeout its __exit__ calls
        # shutdown(wait=True) and blocks until the hung LLM finishes (~30s+).
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            fut = pool.submit(_invoke)
            text_out = fut.result(timeout=COMPRESS_TIMEOUT_S)
            if self.accept_summary(text_out):
                return self.strip_think(text_out), True
            logger.warning(
                "middle compression rejected; keeping prior or extractive"
            )
        except FuturesTimeout:
            logger.warning(
                "middle compression timed out after %ss; keeping prior",
                COMPRESS_TIMEOUT_S,
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "middle compression LLM failed; keeping prior or extractive"
            )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        keep = (on_failure_keep or prior or "").strip()
        if keep:
            return keep, False
        return body[:2000], True
