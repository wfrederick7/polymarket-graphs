from __future__ import annotations

from dataclasses import dataclass
import os

from .env import load_dotenv


@dataclass(frozen=True)
class Config:
    db_path: str
    gamma_url: str
    clob_url: str
    cohere_api_key: str | None
    cohere_model: str
    cohere_base_url: str
    openrouter_api_key: str | None
    openrouter_model: str
    openrouter_base_url: str
    openrouter_site_url: str | None
    openrouter_app_name: str | None

    @classmethod
    def from_env(cls) -> "Config":
        load_dotenv()
        return cls(
            db_path=os.getenv("POLY_ARB_DB", "data/poly_arb.sqlite3"),
            gamma_url=os.getenv("POLYMARKET_GAMMA_URL", "https://gamma-api.polymarket.com").rstrip("/"),
            clob_url=os.getenv("POLYMARKET_CLOB_URL", "https://clob.polymarket.com").rstrip("/"),
            cohere_api_key=os.getenv("COHERE_API_KEY") or None,
            cohere_model=os.getenv("COHERE_EMBED_MODEL", "embed-v4.0"),
            cohere_base_url=os.getenv("COHERE_BASE_URL", "https://api.cohere.com").rstrip("/"),
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
            openrouter_model=os.getenv("OPENROUTER_MODEL", "google/gemini-3-flash-preview"),
            openrouter_base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/"),
            openrouter_site_url=os.getenv("OPENROUTER_SITE_URL") or None,
            openrouter_app_name=os.getenv("OPENROUTER_APP_NAME") or "Polymarket Literal Arb",
        )

    def with_api_keys(
        self,
        cohere_api_key: str | None = None,
        openrouter_api_key: str | None = None,
        openrouter_model: str | None = None,
    ) -> "Config":
        return Config(
            db_path=self.db_path,
            gamma_url=self.gamma_url,
            clob_url=self.clob_url,
            cohere_api_key=cohere_api_key or self.cohere_api_key,
            cohere_model=self.cohere_model,
            cohere_base_url=self.cohere_base_url,
            openrouter_api_key=openrouter_api_key or self.openrouter_api_key,
            openrouter_model=openrouter_model or self.openrouter_model,
            openrouter_base_url=self.openrouter_base_url,
            openrouter_site_url=self.openrouter_site_url,
            openrouter_app_name=self.openrouter_app_name,
        )
