from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


def _detect_project_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "data" / "corpus.json").exists():
        return cwd
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "data" / "corpus.json").exists():
        return source_root
    return cwd


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_mode: Literal["mock", "local", "openai"] = "mock"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    allow_byok: bool = True
    project_root: Path = _detect_project_root()
    corpus_path: Path | None = None
    eval_dataset_path: Path | None = None
    runtime_dir: Path | None = None

    @property
    def resolved_corpus_path(self) -> Path:
        return self.corpus_path or self.project_root / "data" / "corpus.json"

    @property
    def resolved_eval_dataset_path(self) -> Path:
        return (
            self.eval_dataset_path or self.project_root / "data" / "eval_dataset.json"
        )

    @property
    def resolved_runtime_dir(self) -> Path:
        return self.runtime_dir or self.project_root / ".runtime"


settings = Settings()
