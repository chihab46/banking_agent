"""Environment configuration without loading secrets into logs or subprocesses."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import re
import shlex
from urllib.parse import urlsplit


class ConfigError(ValueError):
    pass


def load_env(path: str | Path = ".env") -> None:
    path = Path(path)
    if not path.is_file():
        return
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ConfigError(f"Invalid environment assignment at {path}:{number}")
        try:
            parts = shlex.split(value, comments=True)
        except ValueError as exc:
            raise ConfigError(f"Invalid quoting at {path}:{number}") from exc
        if len(parts) > 1:
            raise ConfigError(f"Quote values containing spaces at {path}:{number}")
        os.environ.setdefault(key, parts[0] if parts else "")


@dataclass(frozen=True)
class Settings:
    model: str
    base_url: str
    api_key: str = field(default="", repr=False)
    response_format: str = "json_schema"
    timeout: float = 60
    max_retries: int = 2
    temperature: float | None = None
    provider: str = "huggingface"
    extraction_mode: str = "spans"
    adapter_path: str | None = None
    local_device: str = "auto"
    load_in_4bit: bool = False
    max_new_tokens: int = 512

    def __post_init__(self):
        if not self.model.strip():
            raise ConfigError("Set LLM_MODEL in .env to a model available from your provider")
        url = urlsplit(self.base_url)
        if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ConfigError("LLM_BASE_URL must be an HTTP(S) API prefix without credentials, query or fragment")
        if self.provider != "local" and url.hostname in ("api.openai.com", "router.huggingface.co") and not self.api_key:
            raise ConfigError("Set HF_TOKEN for Hugging Face, or LLM_API_KEY for your provider")
        if self.response_format not in ("json_schema", "json_object", "text"):
            raise ConfigError("LLM_RESPONSE_FORMAT must be json_schema, json_object, or text")
        if not math.isfinite(self.timeout) or self.timeout <= 0 or not 0 <= self.max_retries <= 10:
            raise ConfigError("LLM_TIMEOUT must be positive; LLM_MAX_RETRIES must be between 0 and 10")
        if self.temperature is not None and (not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2):
            raise ConfigError("LLM_TEMPERATURE must be between 0 and 2")
        if self.extraction_mode not in ("spans", "canonical"):
            raise ConfigError("LLM_EXTRACTION_MODE must be spans or canonical")
        if self.local_device not in ("auto", "cuda", "cpu"):
            raise ConfigError("LLM_LOCAL_DEVICE must be auto, cuda, or cpu")
        if not 1 <= self.max_new_tokens <= 8192:
            raise ConfigError("LLM_MAX_NEW_TOKENS must be between 1 and 8192")
        if self.adapter_path and (self.provider != "local" or self.extraction_mode != "canonical"):
            raise ConfigError("LLM_ADAPTER_PATH requires the local provider and canonical extraction mode")

    @classmethod
    def from_env(cls) -> "Settings":
        provider = os.environ.get("LLM_PROVIDER", "huggingface").strip().lower()
        if provider not in ("huggingface", "openai", "custom", "local"):
            raise ConfigError("LLM_PROVIDER must be huggingface, openai, custom, or local")
        default_url = "https://router.huggingface.co/v1" if provider == "huggingface" else "https://api.openai.com/v1"
        base_url = os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or default_url
        host = urlsplit(base_url).hostname
        # Do not accidentally send an unrelated provider's token to another host.
        key_alias = "HF_TOKEN" if host == "router.huggingface.co" else "OPENAI_API_KEY" if host == "api.openai.com" else None
        api_key = os.environ.get("LLM_API_KEY") or (os.environ.get(key_alias, "") if key_alias else "")
        if provider == "custom" and not os.environ.get("LLM_BASE_URL"):
            raise ConfigError("Set LLM_BASE_URL for a custom endpoint")
        quantized = os.environ.get("LLM_LOAD_IN_4BIT", "false").lower()
        if quantized not in ("true", "false", "1", "0"):
            raise ConfigError("LLM_LOAD_IN_4BIT must be true or false")
        try:
            return cls(
                model=os.environ.get("LLM_MODEL") or os.environ.get("OPENAI_MODEL", ""),
                base_url=base_url.rstrip("/"), api_key=api_key,
                response_format=os.environ.get("LLM_RESPONSE_FORMAT", "json_schema"),
                timeout=float(os.environ.get("LLM_TIMEOUT", "60")),
                max_retries=int(os.environ.get("LLM_MAX_RETRIES", "2")),
                temperature=float(os.environ["LLM_TEMPERATURE"]) if os.environ.get("LLM_TEMPERATURE") else None,
                provider=provider,
                extraction_mode=os.environ.get("LLM_EXTRACTION_MODE", "canonical" if provider == "local" else "spans"),
                adapter_path=os.environ.get("LLM_ADAPTER_PATH") or None,
                local_device=os.environ.get("LLM_LOCAL_DEVICE", "auto"),
                load_in_4bit=quantized in ("true", "1"),
                max_new_tokens=int(os.environ.get("LLM_MAX_NEW_TOKENS", "512")),
            )
        except (ValueError, OverflowError) as exc:
            if isinstance(exc, ConfigError):
                raise
            raise ConfigError("Invalid numeric model configuration") from exc
