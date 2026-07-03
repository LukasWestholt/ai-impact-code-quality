"""Configuration management for the project."""

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Absolute path to the repo-root .env so nested BaseSettings (built via
# default_factory) and background processes load it regardless of CWD.
_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class RedisConfig(BaseSettings):
    """Redis connection configuration."""

    host: str = Field(
        default="localhost",
        description="Redis host",
    )
    port: int = Field(
        default=6379,
        ge=1,
        le=65535,
        description="Redis port",
    )
    db: int = Field(
        default=0,
        ge=0,
        le=15,
        description="Redis database number",
    )
    password: Optional[str] = Field(
        default=None,
        description="Redis password",
    )

    cache_prefix: str = Field(
        default="githubkit:",
        description="Cache key prefix for githubkit",
    )

    model_config = SettingsConfigDict(
        env_prefix="REDIS_",
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )


class GitHubConfig(BaseSettings):
    """GitHub API configuration."""

    token: Optional[str] = Field(
        default=None,
        description="GitHub personal access token",
    )
    cache_enabled: bool = Field(
        default=True,
        description="Enable caching for GitHub API responses",
    )

    model_config = SettingsConfigDict(
        env_prefix="GITHUB_",
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )


class AnalysisConfig(BaseSettings):
    """Code analysis configuration."""

    clone_timeout: int = Field(
        default=300,
        ge=30,
        description="Git clone timeout in seconds",
    )
    analysis_timeout: int = Field(
        default=600,
        ge=60,
        description="Analysis timeout in seconds",
    )

    model_config = SettingsConfigDict(
        env_prefix="ANALYSIS_",
        case_sensitive=False,
    )


class LoggingConfig(BaseSettings):
    """Logging configuration."""

    level: str = Field(
        default="INFO",
        description="Log level: DEBUG, INFO, WARNING, ERROR, CRITICAL",
    )
    file: Optional[Path] = Field(
        default=None,
        description="Log file path",
    )

    model_config = SettingsConfigDict(
        env_prefix="LOG_",
        case_sensitive=False,
    )


class Settings(BaseSettings):
    """Main application settings."""

    debug: bool = Field(
        default=False,
        description="Enable debug mode",
    )
    version: str = Field(
        default="0.1.0",
        description="Application version",
    )

    redis: RedisConfig = Field(
        default_factory=RedisConfig,
        description="Redis configuration",
    )
    github: GitHubConfig = Field(
        default_factory=GitHubConfig,
        description="GitHub configuration",
    )
    analysis: AnalysisConfig = Field(
        default_factory=AnalysisConfig,
        description="Analysis configuration",
    )
    logging: LoggingConfig = Field(
        default_factory=LoggingConfig,
        description="Logging configuration",
    )

    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="allow",
    )


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get or create settings instance."""
    global _settings  # noqa: PLW0603
    if _settings is None:
        _settings = Settings()
    return _settings


def reload_settings() -> Settings:
    """Reload settings from environment."""
    global _settings  # noqa: PLW0603
    _settings = Settings()
    return _settings
