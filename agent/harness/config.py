from __future__ import annotations

import json
import logging
import os
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from harness.enums import ApprovalMode


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, value)


# Hard caps / defaults — override via env (also mirrored on Settings).
MAX_VISIBLE_MESSAGES = _env_int("MAX_VISIBLE_MESSAGES", 100)
MAX_MESSAGES_LIMIT = MAX_VISIBLE_MESSAGES
DEFAULT_MAX_MESSAGES = min(
    _env_int("DEFAULT_MAX_MESSAGES", MAX_VISIBLE_MESSAGES),
    MAX_MESSAGES_LIMIT,
)


def _env_int_aliased(primary: str, legacy: str, default: int) -> int:
    """Read primary env, then legacy name, then default."""
    import os

    raw = os.getenv(primary)
    if raw is None or str(raw).strip() == "":
        raw = os.getenv(legacy)
    if raw is None or str(raw).strip() == "":
        return int(default)
    return int(str(raw).strip())


MAX_LLM_CALLS_LIMIT = _env_int_aliased("MAX_LLM_CALLS_LIMIT", "MAX_TURNS_LIMIT", 50)
DEFAULT_MAX_LLM_CALLS = min(
    _env_int_aliased("DEFAULT_MAX_LLM_CALLS", "DEFAULT_MAX_TURNS", 25),
    MAX_LLM_CALLS_LIMIT,
)
LEDGER_MAX_ENTRIES = _env_int("LEDGER_MAX_ENTRIES", 50)
LEDGER_MAX_VALUE_CHARS = _env_int("LEDGER_MAX_VALUE_CHARS", 200)
LEDGER_MAX_DESCRIPTION_CHARS = _env_int("LEDGER_MAX_DESCRIPTION_CHARS", 300)
LEDGER_MAX_NOTE_CHARS = _env_int("LEDGER_MAX_NOTE_CHARS", 200)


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
    opensearch_memory_index: str
    opensearch_session_index: str
    opensearch_resume_claim_index: str
    opensearch_ledger_index: str
    session_data_dir: Path
    ledger_max_entries: int = 50
    ledger_max_value_chars: int = 200
    ledger_max_description_chars: int = 300
    ledger_max_note_chars: int = 200
    max_visible_messages: int = 100
    default_max_messages: int = 100
    max_llm_calls_limit: int = 50
    default_max_llm_calls: int = 25
    # context budgets (approx tokens ~ chars/4)
    resume_claim_ttl_seconds: int = 300
    budget_system: int = 800
    budget_user_md: int = 600
    budget_agent_md: int = 600
    budget_start_turns: int = 1200
    budget_compressed: int = 1200
    budget_middle_turns: int = 1500
    budget_tail_turns: int = 2500
    budget_ltm: int = 600
    ltm_every_n_turns: int = 1
    judge_max_rounds: int = 2
    budget_total: int = 8900
    start_n: int = 2
    # Deprecated: middle live window is token-budgeted via context_window_budget.
    middle_n: int = 4
    tail_n: int = 6
    # Live middle turn-groups packed newest-first up to this many tokens.
    context_window_budget: int = 1500
    io_workers: int = 4
    approval_mode: ApprovalMode = ApprovalMode.CONFIRM
    harness_api_key: str = ""
    # External canvas-as-agent (AzmAgentClient /agents/chat/completions)
    azm_agent_base_url: str = ""
    azm_agent_api_key: str = ""
    azm_agent_api_version: str = "v1"
    mcp_servers: dict[str, str] = field(default_factory=dict)
    mcp_headers: dict[str, str] = field(default_factory=dict)
    # Dir of X25519 private PEMs named {alias}.pem (sealed-box credentials).
    mcp_keys_dir: Path = field(default_factory=lambda: Path(""))
    # Harness-owned F0 guardrails / tool instructions (first SystemMessage).
    harness_system_prompt: str = ""

    @staticmethod
    def _parse_str_dict(raw: str, *, env_name: str) -> dict[str, str]:
        text = (raw or "").strip()
        if not text:
            return {}
        try:
            data = json.loads(text)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{env_name} must be a JSON object: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{env_name} must be a JSON object")
        return {
            str(k).strip(): str(v).strip()
            for k, v in data.items()
            if str(k).strip() and v is not None and str(v).strip()
        }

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
            opensearch_memory_index=os.getenv(
                "OPENSEARCH_MEMORY_INDEX", "supersupport_session_memory"
            ),
            opensearch_session_index=os.getenv(
                "OPENSEARCH_SESSION_INDEX", "supersupport_sessions"
            ),
            opensearch_resume_claim_index=os.getenv(
                "OPENSEARCH_RESUME_CLAIM_INDEX", "supersupport_resume_claims"
            ),
            opensearch_ledger_index=os.getenv(
                "OPENSEARCH_LEDGER_INDEX", "supersupport_session_ledger"
            ),
            ledger_max_entries=LEDGER_MAX_ENTRIES,
            ledger_max_value_chars=LEDGER_MAX_VALUE_CHARS,
            ledger_max_description_chars=LEDGER_MAX_DESCRIPTION_CHARS,
            ledger_max_note_chars=LEDGER_MAX_NOTE_CHARS,
            max_visible_messages=MAX_VISIBLE_MESSAGES,
            default_max_messages=DEFAULT_MAX_MESSAGES,
            max_llm_calls_limit=MAX_LLM_CALLS_LIMIT,
            default_max_llm_calls=DEFAULT_MAX_LLM_CALLS,
            resume_claim_ttl_seconds=max(
                1, int(os.getenv("RESUME_CLAIM_TTL_SECONDS", "300"))
            ),
            session_data_dir=Path(
                os.getenv("SESSION_DATA_DIR", str(default_sessions))
            ),
            ltm_every_n_turns=int(os.getenv("LTM_EVERY_N_TURNS", "1")),
            judge_max_rounds=int(os.getenv("JUDGE_MAX_ROUNDS", "2")),
            io_workers=max(1, int(os.getenv("HARNESS_IO_WORKERS", "4"))),
            approval_mode=(
                ApprovalMode.AUTO
                if (os.getenv("HARNESS_APPROVAL_MODE", "confirm") or "")
                .strip()
                .lower()
                == ApprovalMode.AUTO
                else ApprovalMode.CONFIRM
            ),
            harness_api_key=(os.getenv("HARNESS_API_KEY") or "").strip(),
            azm_agent_base_url=(os.getenv("AZM_AGENT_BASE_URL") or "").strip(),
            azm_agent_api_key=(os.getenv("AZM_AGENT_API_KEY") or "").strip(),
            azm_agent_api_version=(os.getenv("AZM_AGENT_API_VERSION") or "v1").strip() or "v1",
            mcp_servers=cls._parse_str_dict(
                os.getenv("MCP_SERVERS_JSON", ""), env_name="MCP_SERVERS_JSON"
            ),
            mcp_headers=cls._parse_str_dict(
                os.getenv("MCP_HEADERS_JSON", ""), env_name="MCP_HEADERS_JSON"
            ),
            mcp_keys_dir=Path(
                os.getenv("MCP_KEYS_DIR")
                or os.getenv("MCP_RSA_KEYS_DIR")  # back-compat alias
                or str(root / "data" / "mcp_keys")
            ),
            harness_system_prompt=(
                os.getenv("HARNESS_SYSTEM_PROMPT")
                or ""
            ).strip(),
        )


_settings: Settings | None = None



_log = logging.getLogger(__name__)


def classify_llm_provider(base_url: str) -> str:
    """Return ``openrouter``, ``openai``, or ``other`` from chat completions base URL."""
    host = (urlparse((base_url or "").strip()).hostname or "").lower()
    if host in {"openrouter.ai", "www.openrouter.ai"} or host.endswith(".openrouter.ai"):
        return "openrouter"
    if host in {"api.openai.com", "openai.com"} or host.endswith(".openai.com"):
        return "openai"
    return "other"


def warn_if_nonstandard_llm_provider(settings: "Settings | None" = None) -> None:
    """Warn once: we do not parse ``<think>`` tags; only OpenRouter/OpenAI are assumed."""
    s = settings or get_settings()
    kind = classify_llm_provider(s.openrouter_base_url)
    if kind in {"openrouter", "openai"}:
        return
    _log.warning(
        "LLM base URL %r is not OpenRouter or OpenAI (classified=%s). "
        "This stack does not parse <think> tags in model text — use OpenRouter or "
        "OpenAI (native reasoning parts) for thinking UX; other providers may embed "
        "think markup in the answer stream.",
        s.openrouter_base_url,
        kind,
    )


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings.from_env()
    return _settings


def reset_settings() -> None:
    global _settings
    _settings = None


_io_executor: ThreadPoolExecutor | None = None


def get_io_executor() -> ThreadPoolExecutor:
    """Process-scoped pool for blocking IO (context build, TTS prefetch, etc.)."""
    global _io_executor
    if _io_executor is None:
        workers = get_settings().io_workers
        _io_executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="harness-io"
        )
    return _io_executor



# Re-export credential helpers (implementation: harness.cipher).
from harness.cipher import decrypt_mcp_credentials, encrypt_mcp_credentials  # noqa: E402

