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


def available_locales(message_id: str | None = None) -> list[str]:
    if message_id:
        return sorted((_MESSAGES.get(message_id) or {}).keys())
    langs: set[str] = set()
    for table in _MESSAGES.values():
        langs.update(table.keys())
    return sorted(langs)


def messages_catalog() -> Mapping[str, Mapping[str, str]]:
    return _MESSAGES
