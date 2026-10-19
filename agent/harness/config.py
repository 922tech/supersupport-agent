from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str
    openrouter_model: str
    openrouter_judge_model: str
    openrouter_base_url: str
    openrouter_embedding_model: str
    embedding_dims: int
    http_proxy: str
    opensearch_host: str
    opensearch_port: int
    opensearch_user: str
    opensearch_password: str
    opensearch_history_index: str
    opensearch_mem0_index: str
    opensearch_kb_index: str
    session_data_dir: Path
    postgres_host: str
    postgres_port: int
    postgres_user: str
    postgres_password: str
    postgres_db: str
    # context budgets (approx tokens ~ chars/4)
    budget_system: int = 800
    budget_user_md: int = 600
    budget_agent_md: int = 600
    budget_start_turns: int = 1200
    budget_compressed: int = 800
    budget_middle_turns: int = 1500
    budget_tail_turns: int = 2500
    budget_ltm: int = 600
    ltm_user_id: str = "supersupport-default-user"
    ltm_every_n_turns: int = 3
    judge_max_rounds: int = 2
    budget_total: int = 8500
    start_n: int = 2
    middle_n: int = 4
    tail_n: int = 6

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @classmethod
    def from_env(cls) -> Settings:
        root = Path(__file__).resolve().parents[1]
        default_sessions = root / "data" / "sessions"
        return cls(
            openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", ""),
            openrouter_model=os.getenv("OPENROUTER_MODEL", "openai/gpt-5-nano"),
            openrouter_judge_model=os.getenv(
                "OPENROUTER_JUDGE_MODEL", "z-ai/glm-5.3"
            ),
            openrouter_base_url=os.getenv(
                "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
            ),
            openrouter_embedding_model=os.getenv(
                "OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-large"
            ),
            embedding_dims=int(os.getenv("EMBEDDING_DIMS", "3072")),
            http_proxy=os.getenv("HTTP_PROXY", "http://127.0.0.1:1085"),
            opensearch_host=os.getenv("OPENSEARCH_HOST", "127.0.0.1"),
            opensearch_port=int(os.getenv("OPENSEARCH_PORT", "1201")),
            opensearch_user=os.getenv("OPENSEARCH_USER", "admin"),
            opensearch_password=os.getenv("OPENSEARCH_PASSWORD", ""),
            opensearch_history_index=os.getenv(
                "OPENSEARCH_HISTORY_INDEX", "supersupport_history"
            ),
            opensearch_mem0_index=os.getenv("OPENSEARCH_MEM0_INDEX", "mem0_memories"),
            opensearch_kb_index=os.getenv("OPENSEARCH_KB_INDEX", "supersupport_kb"),
            session_data_dir=Path(
                os.getenv("SESSION_DATA_DIR", str(default_sessions))
            ),
            postgres_host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
            postgres_port=int(os.getenv("POSTGRES_PORT", "5432")),
            postgres_user=os.getenv("POSTGRES_USER", "postgres"),
            postgres_password=os.getenv("POSTGRES_PASSWORD", ""),
            postgres_db=os.getenv("POSTGRES_DB", "mem0"),
            ltm_user_id=os.getenv(
                "LTM_USER_ID", "supersupport-default-user"
            ),
            ltm_every_n_turns=int(os.getenv("LTM_EVERY_N_TURNS", "3")),
            judge_max_rounds=int(os.getenv("JUDGE_MAX_ROUNDS", "2")),
        )


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings.from_env()
    return _settings


def reset_settings() -> None:
    global _settings
    _settings = None
