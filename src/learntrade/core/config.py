"""
Settings: ``config/learntrade.toml`` (optional) plus LEARNTRADE_* variables from ``.env`` or the
environment. Everything has a default, so LearnTrade runs without either. Unknown settings are
ignored.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_DATA_DIR = "./data"


class WorkspaceConfig(BaseModel):
    data_dir: Path = Path(DEFAULT_DATA_DIR)


class DataProvidersConfig(BaseModel):
    """Where each kind of data comes from. Prices use the first source that works; financials and
    news are collected from every source listed."""

    prices: list[str] = Field(default_factory=lambda: ["yahoo"])
    fundamentals: list[str] = Field(default_factory=lambda: ["sec_edgar", "yahoo"])
    corporate_actions: list[str] = Field(default_factory=lambda: ["yahoo"])
    news: list[str] = Field(default_factory=lambda: ["rss", "gnews"])


class DataConfig(BaseModel):
    providers: DataProvidersConfig = Field(default_factory=DataProvidersConfig)
    # Feed addresses for the `rss` news source; may use {ticker}, {symbol}, {mic}.
    # Empty = Yahoo Finance's headline feed.
    news_feeds: list[str] = Field(default_factory=list)


class AppConfig(BaseModel):
    workspace: WorkspaceConfig = Field(default_factory=WorkspaceConfig)
    markets_enabled: list[str] = Field(default_factory=lambda: ["XNYS"])
    data: DataConfig = Field(default_factory=DataConfig)


class AppSecrets(BaseSettings):
    """LEARNTRADE_* values from ``.env`` or the environment."""

    model_config = SettingsConfigDict(env_prefix="LEARNTRADE_", env_file=".env", extra="ignore")

    sec_user_agent: str = ""              # SEC EDGAR asks for a name and email
    data_dir: str = DEFAULT_DATA_DIR
    config_file: str = "./config/learntrade.toml"


def load_config(config_path: Path | None = None) -> AppConfig:
    """The settings file (defaults if there is none); LEARNTRADE_DATA_DIR overrides the data folder."""
    secrets = AppSecrets()
    cfg = _read(config_path or Path(secrets.config_file))
    if secrets.data_dir and secrets.data_dir != DEFAULT_DATA_DIR:
        cfg.workspace.data_dir = Path(secrets.data_dir).expanduser()
    return cfg


def _read(path: Path) -> AppConfig:
    if not path.exists():
        return AppConfig()
    raw: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    enabled = (raw.pop("markets", None) or {}).get("enabled")     # [markets] enabled = [...]
    return AppConfig(**raw, **({"markets_enabled": enabled} if enabled else {}))


_config: AppConfig | None = None


def get_config() -> AppConfig:
    """The settings, read once."""
    global _config
    if _config is None:
        _config = load_config()
    return _config
