from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_mode: str = "mock"  # "mock" | "openai"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    project_root: Path = Path(__file__).resolve().parents[2]
    corpus_path: Path | None = None

    @property
    def resolved_corpus_path(self) -> Path:
        return self.corpus_path or (self.project_root / "data" / "corpus.json")


settings = Settings()
