"""Minimal harness UI/system strings by locale (not LLM prompts)."""

from __future__ import annotations

from typing import Mapping

# message_id -> locale -> text. Missing locale falls back to "en".
_MESSAGES: dict[str, dict[str, str]] = {
    "empty_utterance": {
        "en": "I did not catch that. Could you say it again?",
        "de": "Das habe ich nicht verstanden. Könnten Sie das bitte wiederholen?",
        "es": "No capté eso. ¿Podría repetirlo?",
        "fr": "Je n’ai pas saisi. Pourriez-vous répéter ?",
        "fa": "متوجه نشدم. می‌توانید دوباره بگویید؟",
        "ar": "لم أفهم ذلك. هل يمكنك الإعادة؟",
    },
    "bridge_abort_turn": {
        "en": "I cannot continue with that request right now.",
        "de": "Ich kann diese Anfrage gerade nicht fortsetzen.",
        "es": "No puedo continuar con esa solicitud ahora.",
        "fr": "Je ne peux pas poursuivre cette demande pour le moment.",
        "fa": "الان نمی‌توانم این درخواست را ادامه دهم.",
        "ar": "لا أستطيع متابعة هذا الطلب الآن.",
    },
    # emit_status wait lines (en + fa)
    "status_continuing_draft": {
        "en": "Continuing with the current draft…",
        "fa": "در حال ادامه با پیش‌نویس فعلی…",
    },
    "status_revising_draft": {
        "en": "Revising the draft…",
        "fa": "در حال بازنگری پیش‌نویس…",
    },
    "status_thinking": {
        "en": "Thinking about your question…",
        "fa": "در حال فکر کردن به سؤال شما…",
    },
    "status_compressing": {
        "en": "Compressing earlier conversation…",
        "fa": "در حال فشرده‌سازی گفتگوی قبلی…",
    },
    "status_retrieve_kb": {
        "en": "Checking the product knowledge base…",
        "fa": "در حال بررسی پایگاه دانش محصول…",
    },
    "status_list_pages": {
        "en": "Looking up available help pages…",
        "fa": "در حال یافتن صفحات راهنما…",
    },
    "status_search_session": {
        "en": "Searching earlier turns in this chat…",
        "fa": "در حال جستجو در پیام‌های قبلی این گفتگو…",
    },
    "status_list_mcp_tools": {
        "en": "Checking available MCP tools…",
        "fa": "در حال بررسی ابزارهای MCP موجود…",
    },
    "status_call_mcp_tool": {
        "en": "Calling a tool…",
        "fa": "در حال فراخوانی ابزار…",
    },
    "status_memory_edit": {
        "en": "Saving that to memory…",
        "fa": "در حال ذخیره در حافظه…",
    },
    "status_memory_read": {
        "en": "Reading session memory…",
        "fa": "در حال خواندن حافظه نشست…",
    },
    "status_using_tool": {
        "en": "Using {name}…",
        "fa": "در حال استفاده از {name}…",
    },
    "status_working": {
        "en": "Working on it…",
        "fa": "در حال انجام کار…",
    },
}


def normalize_locale(value: str | None) -> str:
    """BCP47-ish → primary language subtag, lowercased. Default en."""
    raw = (value or "").strip().replace("_", "-")
    if not raw:
        return "en"
    primary = raw.split("-", 1)[0].lower()
    return primary or "en"


def t(message_id: str, locale: str | None = None, **kwargs: object) -> str:
    """Resolve a harness message for the user locale."""
    lang = normalize_locale(locale)
    table = _MESSAGES.get(message_id) or {}
    text = table.get(lang) or table.get("en") or message_id
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:  # noqa: BLE001
            return text
    return text


def t_turn(message_id: str, **kwargs: object) -> str:
    """Resolve a harness message using the active turn locale (fallback en)."""
    locale: str | None = None
    try:
        from harness.turn_scope import get_turn_scope

        scope = get_turn_scope()
        if scope is not None:
            locale = scope.locale
    except Exception:  # noqa: BLE001
        locale = None
    return t(message_id, locale, **kwargs)


def available_locales(message_id: str | None = None) -> list[str]:
    if message_id:
        return sorted((_MESSAGES.get(message_id) or {}).keys())
    langs: set[str] = set()
    for table in _MESSAGES.values():
        langs.update(table.keys())
    return sorted(langs)


def messages_catalog() -> Mapping[str, Mapping[str, str]]:
    return _MESSAGES
