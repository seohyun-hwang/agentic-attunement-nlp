"""Settings come from environment variables, with backend/.env as an optional source."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _load_env_file(path: Path) -> None:
    """Read KEY=VALUE lines into the environment without overriding existing variables."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


def _number(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    host: str = "localhost"
    port: int = 8000
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "llama3"
    vision_model: str = ""
    emotion_provider: str = "auto"
    emotion_api_url: str = ""
    emotion_api_field: str = "image"
    emotion_python: str = ""
    blur_threshold: float = 12.0
    memory_turns: int = 6
    llm_timeout: float = 120.0
    emotion_timeout: float = 60.0
    cors_origins: tuple[str, ...] = ("*",)
    warm_up: bool = False
    frontend_dir: Path | None = None


def _find_frontend() -> Path | None:
    override = os.environ.get("FRONTEND_DIR", "").strip()
    candidates = [Path(override)] if override else [BACKEND_DIR.parent, BACKEND_DIR.parent / "public"]
    for candidate in candidates:
        if (candidate / "index.html").is_file():
            return candidate.resolve()
    return None


def load_settings() -> Settings:
    _load_env_file(BACKEND_DIR / ".env")
    env = os.environ.get
    origins = tuple(o.strip() for o in env("CORS_ORIGINS", "*").split(",") if o.strip())
    return Settings(
        host=env("HOST", "localhost").strip() or "localhost",
        port=int(_number("PORT", 8000)),
        ollama_url=(env("OLLAMA_URL", "").strip() or "http://localhost:11434").rstrip("/"),
        llm_model=env("LLM_MODEL", "").strip() or "llama3",
        vision_model=env("VISION_MODEL", "").strip(),
        emotion_provider=(env("EMOTION_PROVIDER", "").strip() or "auto").lower(),
        emotion_api_url=env("EMOTION_API_URL", "").strip(),
        emotion_api_field=env("EMOTION_API_FIELD", "").strip() or "image",
        emotion_python=env("EMOTION_PYTHON", "").strip(),
        blur_threshold=_number("BLUR_THRESHOLD", 12.0),
        memory_turns=max(0, int(_number("MEMORY_TURNS", 6))),
        llm_timeout=_number("LLM_TIMEOUT", 120.0),
        emotion_timeout=_number("EMOTION_TIMEOUT", 60.0),
        cors_origins=origins or ("*",),
        warm_up=env("WARM_UP", "1").strip().lower() not in ("0", "false", "no", "off"),
        frontend_dir=_find_frontend(),
    )
