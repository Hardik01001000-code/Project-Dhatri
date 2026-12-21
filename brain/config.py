"""Configuration loader for Project Dhatri's Split-Brain microservice."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BRAIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BRAIN_DIR.parent


def _load_env_files() -> None:
    """Load environment variables from repo root and brain/.env without overriding OS env."""
    for env_path in (PROJECT_ROOT / ".env", BRAIN_DIR / ".env"):
        if env_path.is_file():
            load_dotenv(env_path, override=False)


def _read_shared_brain_config() -> dict:
    """Best-effort read of shared config_manager brain settings without hard failure."""
    try:
        from config_manager import config as shared_config

        return dict(shared_config.config.get("brain", {}) or {})
    except Exception:
        return {}


def _resolve_oauth_paths(
    project_root: Path, brain_dir: Path
) -> tuple[Path, Path]:
    """Resolve Google OAuth credentials.json and token.json from root or brain/."""
    env_creds = os.getenv("DHATRI_GOOGLE_CREDENTIALS")
    env_token = os.getenv("DHATRI_GOOGLE_TOKEN")

    if env_creds:
        creds_path = Path(env_creds)
    elif (brain_dir / "credentials.json").is_file():
        creds_path = brain_dir / "credentials.json"
    else:
        creds_path = project_root / "credentials.json"

    if env_token:
        token_path = Path(env_token)
    elif (brain_dir / "token.json").is_file() or creds_path.parent == brain_dir:
        token_path = brain_dir / "token.json"
    else:
        token_path = project_root / "token.json"

    return creds_path, token_path


@dataclass
class BrainConfig:
    """Typed runtime configuration for Split-Brain components."""

    project_root: Path = field(default_factory=lambda: PROJECT_ROOT)
    brain_dir: Path = field(default_factory=lambda: BRAIN_DIR)
    db_path: Path = field(default_factory=lambda: BRAIN_DIR / "dhatri.db")
    inbox_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "Dhatri_Inbox")
    processed_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "Dhatri_Inbox" / "processed"
    )
    credentials_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "credentials.json"
    )
    token_path: Path = field(default_factory=lambda: PROJECT_ROOT / "token.json")

    ollama_base_url: str = "http://127.0.0.1:11434"
    local_model: str = "qwen3.5:2b"
    embed_model: str = "nomic-embed-text"
    embed_dim: int = 768
    local_temperature: float = 0.0
    num_ctx: int = 2048
    keep_alive: str = "2m"
    ollama_timeout_sec: float = 90.0
    auto_start_ollama: bool = True
    ollama_startup_timeout_sec: float = 15.0
    ollama_binary: str = ""

    cloud_primary_model: str = "gemini-4-hydrogen"
    cloud_fallback_model: str = "gemini-3.5-flash-lite"
    gemini_api_key: str = ""

    scheduler_poll_seconds: int = 60
    janitor_interval_seconds: int = 86400
    default_reminder_duration_minutes: int = 30
    default_ephemeral_ttl_hours: int = 24
    enable_toast_notifications: bool = True

    service_host: str = "127.0.0.1"
    service_port: int = 8001

    master_guard_enabled: bool = True
    master_name: str = "Hardik"
    master_face_label: str = "Hardik"
    master_password_hash: str = ""
    master_unlock_ttl_seconds: int = 300
    master_room_override_ttl_seconds: int = 120
    master_block_multi_person: bool = True
    master_min_face_similarity: float = 0.0

    def ensure_directories(self) -> None:
        """Create required local runtime directories (DB parent, inbox, processed)."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)


def load_config(
    *,
    db_path: str | Path | None = None,
    inbox_dir: str | Path | None = None,
    gemini_api_key: str | None = None,
) -> BrainConfig:
    """Load BrainConfig from .env, environment variables, and shared config.json."""
    _load_env_files()
    shared = _read_shared_brain_config()
    creds_path, token_path = _resolve_oauth_paths(PROJECT_ROOT, BRAIN_DIR)

    resolved_inbox = Path(
        inbox_dir or os.getenv("DHATRI_INBOX_DIR") or (PROJECT_ROOT / "Dhatri_Inbox")
    )
    resolved_db = Path(
        db_path or os.getenv("DHATRI_DB_PATH") or (BRAIN_DIR / "dhatri.db")
    )

    ollama_url = (
        os.getenv("OLLAMA_BASE_URL")
        or str(shared.get("ollama_url") or "")
        or "http://127.0.0.1:11434"
    ).rstrip("/")

    num_ctx = int(os.getenv("DHATRI_NUM_CTX") or shared.get("num_ctx") or 2048)
    keep_alive = str(os.getenv("DHATRI_KEEP_ALIVE") or shared.get("keep_alive") or "2m")

    def _env_bool(env_key: str, cfg_key: str, default: bool) -> bool:
        raw_env = os.getenv(env_key)
        if raw_env is not None:
            return raw_env.strip().lower() not in ("0", "false", "no", "off")
        if cfg_key in shared and shared[cfg_key] is not None:
            return bool(shared[cfg_key])
        return default

    master_name = (
        os.getenv("DHATRI_MASTER_NAME")
        or str(shared.get("master_name") or "")
        or "Hardik"
    ).strip()
    master_face_label = (
        os.getenv("DHATRI_MASTER_FACE_LABEL")
        or str(shared.get("master_face_label") or "")
        or master_name
    ).strip()
    master_password_hash = (
        os.getenv("DHATRI_MASTER_PASSWORD_HASH")
        if os.getenv("DHATRI_MASTER_PASSWORD_HASH") is not None
        else str(shared.get("master_password_hash") or "")
    ).strip()
    master_unlock_ttl = max(
        30,
        int(
            os.getenv("DHATRI_MASTER_UNLOCK_TTL_SEC")
            or shared.get("master_unlock_ttl_seconds")
            or 300
        ),
    )
    master_room_ttl = max(
        30,
        int(
            os.getenv("DHATRI_MASTER_ROOM_OVERRIDE_TTL_SEC")
            or shared.get("master_room_override_ttl_seconds")
            or 120
        ),
    )
    master_min_sim = max(
        0.0,
        min(
            1.0,
            float(
                os.getenv("DHATRI_MASTER_MIN_FACE_SIM")
                if os.getenv("DHATRI_MASTER_MIN_FACE_SIM") is not None
                else shared.get("master_min_face_similarity", 0.0) or 0.0
            ),
        ),
    )

    cfg = BrainConfig(
        project_root=PROJECT_ROOT,
        brain_dir=BRAIN_DIR,
        db_path=resolved_db,
        inbox_dir=resolved_inbox,
        processed_dir=resolved_inbox / "processed",
        credentials_path=creds_path,
        token_path=token_path,
        ollama_base_url=ollama_url,
        local_model=os.getenv("DHATRI_LOCAL_MODEL", "qwen3.5:2b"),
        embed_model=os.getenv("DHATRI_EMBED_MODEL", "nomic-embed-text"),
        embed_dim=int(os.getenv("DHATRI_EMBED_DIM", "768")),
        local_temperature=float(os.getenv("DHATRI_LOCAL_TEMPERATURE", "0.0")),
        num_ctx=num_ctx,
        keep_alive=keep_alive,
        ollama_timeout_sec=float(os.getenv("DHATRI_OLLAMA_TIMEOUT", "90.0")),
        auto_start_ollama=(
            os.getenv("DHATRI_AUTO_START_OLLAMA", "1").lower()
            not in ("0", "false", "no")
        ),
        ollama_startup_timeout_sec=float(
            os.getenv("DHATRI_OLLAMA_STARTUP_TIMEOUT", "15.0")
        ),
        ollama_binary=os.getenv("DHATRI_OLLAMA_BINARY", ""),
        cloud_primary_model=os.getenv("DHATRI_CLOUD_PRIMARY", "gemini-4-hydrogen"),
        cloud_fallback_model=os.getenv("DHATRI_CLOUD_FALLBACK", "gemini-3.5-flash-lite"),
        gemini_api_key=(
            gemini_api_key
            if gemini_api_key is not None
            else os.getenv("GEMINI_API_KEY", "")
        ),
        scheduler_poll_seconds=int(os.getenv("DHATRI_SCHEDULER_POLL_SEC", "60")),
        janitor_interval_seconds=int(os.getenv("DHATRI_JANITOR_INTERVAL_SEC", "86400")),
        default_reminder_duration_minutes=int(
            os.getenv("DHATRI_DEFAULT_REMINDER_MINUTES", "30")
        ),
        default_ephemeral_ttl_hours=int(os.getenv("DHATRI_EPHEMERAL_TTL_HOURS", "24")),
        enable_toast_notifications=(
            os.getenv("DHATRI_TOAST_NOTIFICATIONS", "1").lower()
            not in ("0", "false", "no")
        ),
        service_host=os.getenv("DHATRI_BRAIN_HOST", "127.0.0.1"),
        service_port=int(os.getenv("DHATRI_BRAIN_PORT", "8001")),
        master_guard_enabled=_env_bool("DHATRI_MASTER_GUARD", "master_guard_enabled", True),
        master_name=master_name,
        master_face_label=master_face_label,
        master_password_hash=master_password_hash,
        master_unlock_ttl_seconds=master_unlock_ttl,
        master_room_override_ttl_seconds=master_room_ttl,
        master_block_multi_person=_env_bool(
            "DHATRI_MASTER_BLOCK_MULTI_PERSON", "master_block_multi_person", True
        ),
        master_min_face_similarity=master_min_sim,
    )
    cfg.ensure_directories()
    return cfg
