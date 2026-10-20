from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from harness.config import Settings, get_settings


class SessionMemoryRepository(ABC):
    @abstractmethod
    def read(self, session_id: str, target: str, *, user_id: str = "") -> str: ...

    @abstractmethod
    def write(
        self, session_id: str, target: str, content: str, *, user_id: str = ""
    ) -> None: ...


class FileSessionMemoryRepository(SessionMemoryRepository):
    """USER.md is per user_id; AGENT.md stays per session."""

    _FILES = {"user": "USER.md", "agent": "AGENT.md"}

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._settings.session_data_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str, target: str, *, user_id: str = "") -> Path:
        name = self._FILES.get(target)
        if not name:
            raise ValueError(f"Unknown memory target: {target}")

        root = self._settings.session_data_dir
        if target == "user":
            uid = (user_id or self._settings.ltm_user_id or "").strip()
            if not uid:
                raise ValueError("user_id required for USER.md")
            # Stable across chat sessions for the same user.
            d = root / "users" / uid
        else:
            sid = (session_id or "").strip()
            if not sid:
                raise ValueError("session_id required for AGENT.md")
            d = root / "sessions" / sid

        d.mkdir(parents=True, exist_ok=True)
        return d / name

    def read(self, session_id: str, target: str, *, user_id: str = "") -> str:
        path = self._path(session_id, target, user_id=user_id)
        if not path.exists():
            # Migrate legacy session-scoped USER.md once if present.
            if target == "user" and session_id:
                legacy = self._settings.session_data_dir / session_id / "USER.md"
                if legacy.exists():
                    text = legacy.read_text(encoding="utf-8")
                    path.write_text(text, encoding="utf-8")
                    return text
            return ""
        return path.read_text(encoding="utf-8")

    def write(
        self, session_id: str, target: str, content: str, *, user_id: str = ""
    ) -> None:
        path = self._path(session_id, target, user_id=user_id)
        path.write_text(content, encoding="utf-8")
