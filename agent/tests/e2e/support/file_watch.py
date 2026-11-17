"""Assert no unexpected local session files appear during the soak."""

from __future__ import annotations

from pathlib import Path


class FileWatch:
    def __init__(self, dirs: list[Path]) -> None:
        self.dirs = [Path(d) for d in dirs]
        self._before: dict[Path, set[str]] = {}

    def snapshot(self) -> None:
        for d in self.dirs:
            d.mkdir(parents=True, exist_ok=True)
            self._before[d] = {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()}

    def new_files(self) -> list[str]:
        out: list[str] = []
        for d in self.dirs:
            now = {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()}
            for rel in sorted(now - self._before.get(d, set())):
                # Allow pre-provisioned key PEMs only if already present at snapshot.
                out.append(f"{d}/{rel}")
        return out

    def assert_no_new_files(self) -> None:
        found = self.new_files()
        assert not found, f"unexpected local files: {found}"
