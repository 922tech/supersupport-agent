from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str
    openrouter_model: str
    openrouter_judge_model: str
    openrouter_ltm_model: str
    openrouter_base_url: str
    openrouter_embedding_model: str
    openrouter_tts_model: str
    openrouter_tts_voice: str
    openai_api_token: str
    openai_realtime_model: str
    openai_realtime_voice: str
    embedding_dims: int
    http_proxy: str
    opensearch_host: str
    opensearch_port: int
    opensearch_user: str
    opensearch_password: str
    opensearch_history_index: str
    opensearch_mem0_index: str
    opensearch_kb_index: str
    opensearch_checkpoint_index: str
    session_data_dir: Path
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
    ltm_every_n_turns: int = 1
    judge_max_rounds: int = 2
    budget_total: int = 8500
    start_n: int = 2
    middle_n: int = 4
    tail_n: int = 6

    @classmethod
    def from_env(cls) -> Settings:
        root = Path(__file__).resolve().parents[1]
        default_sessions = root / "data" / "sessions"
        return cls(
            openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", ""),
            openrouter_model=os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-20b"),
            openrouter_judge_model=os.getenv(
                "OPENROUTER_JUDGE_MODEL", "qwen/qwen3.7-plus"
            ),
            openrouter_ltm_model=os.getenv(
                "OPENROUTER_LTM_MODEL", "openai/gpt-5-nano"
            ),
            openrouter_base_url=os.getenv(
                "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
            ),
            openrouter_embedding_model=os.getenv(
                "OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-large"
            ),
            openrouter_tts_model=os.getenv(
                "OPENROUTER_TTS_MODEL", "google/gemini-2.5-flash-preview-tts"
            ),
            openrouter_tts_voice=os.getenv("OPENROUTER_TTS_VOICE", "Kore"),
            openai_api_token=os.environ.get("OPENAI_API_TOKEN", "")
            or os.environ.get("OPENAI_API_KEY", ""),
            openai_realtime_model=os.getenv(
                "OPENAI_REALTIME_MODEL", "gpt-realtime-2.1-mini"
            ),
            openai_realtime_voice=os.getenv("OPENAI_REALTIME_VOICE", "alloy"),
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
            opensearch_checkpoint_index=os.getenv(
                "OPENSEARCH_CHECKPOINT_INDEX", "supersupport_checkpoints"
            ),
            session_data_dir=Path(
                os.getenv("SESSION_DATA_DIR", str(default_sessions))
            ),
            ltm_user_id=os.getenv(
                "LTM_USER_ID", "supersupport-default-user"
            ),
            ltm_every_n_turns=int(os.getenv("LTM_EVERY_N_TURNS", "1")),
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
