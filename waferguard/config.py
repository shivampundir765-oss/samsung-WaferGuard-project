"""Application settings backed by pydantic-settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central runtime configuration for WaferGuard."""

    model_config = SettingsConfigDict(
        env_prefix="WAFERGUARD_",
        env_file=".env",
        extra="ignore",
    )

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    seed: int = 2026

    # Paths
    raw_dir: Path = Path("data/raw")
    sop_dir: Path = Path("data/sop")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("artifacts")
    audit_log_path: Path = Path("artifacts/audit/audit_log.jsonl")
    sensor_map_path: Path = Path("configs/sensor_map.yaml")
    train_config_path: Path = Path("configs/train.yaml")
    thresholds_config_path: Path = Path("configs/thresholds.yaml")

    # LLM Provider
    llm_provider: Literal["local", "openai", "anthropic"] = "local"
    llm_model: str = "qwen2.5:7b-instruct"
    llm_api_key: str = ""
    llm_base_url: str = "http://localhost:11434"

    # Concurrency & SLAs
    chunk_size: int = 4096
    max_workers: int | None = None

    def resolve_path(self, path: Path) -> Path:
        """Resolve relative paths against project_root."""
        return path if path.is_absolute() else self.project_root / path
