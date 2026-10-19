from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from harness.config import Settings, get_settings


class SessionMemoryRepository(ABC):
    @abstractmethod
    def read(self, session_id: str, target: str) -> str: ...

    @abstractmethod
    def write(self, session_id: str, target: str, content: str) -> None: ...


class FileSessionMemoryRepository(SessionMemoryRepository):
    """USER.md / AGENT.md per session directory."""

    _FILES = {"user": "USER.md", "agent": "AGENT.md"}

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._settings.session_data_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str, target: str) -> Path:
        name = self._FILES.get(target)
        if not name:
            raise ValueError(f"Unknown memory target: {target}")
        d = self._settings.session_data_dir / session_id
        d.mkdir(parents=True, exist_ok=True)
        return d / name

    def read(self, session_id: str, target: str) -> str:
        path = self._path(session_id, target)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write(self, session_id: str, target: str, content: str) -> None:
        path = self._path(session_id, target)
        path.write_text(content, encoding="utf-8")
