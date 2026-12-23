from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""

    serpapi_key: str = ""
    serper_api_key: str = ""
    google_api_key: str = ""
    google_cse_id: str = ""

    # Postgres connection string (Supabase). Required in production — store.py's
    # connection pool reads this. Use Supabase's pooled ("Transaction mode",
    # port 6543) URI, not the direct 5432 one.
    database_url: str = ""

    debug: bool = True
    host: str = "0.0.0.0"
    port: int = 8000
    max_plans_per_run: int = 30
    search_provider: str = "serpapi"
    llm_provider: str = "openai"
    openai_model: str = "gpt-4o"
    openai_base_url: str = ""
    # Needs a model that supports `effort` (Haiku 5.5, Sonnet/Opus 4.6 and later) —
    # AnthropicProvider always sends it, and Haiku 4.5 rejects it.
    anthropic_model: str = "claude-haiku-5-5"
    # "gemini-2.0-flash" was retired by Google (calls now 404 with "no longer
    # available") — the -latest alias tracks whatever Google currently
    # recommends instead of pinning a dated model name that can be sunset
    # again later.
    gemini_model: str = "gemini-flash-latest"
    # Cheaper models for ingestion's small per-plan tasks (batched short
    # titles, categories, fallback descriptions) — short-input classification
    # and rewording that don't need the extraction model. Page extraction,
    # discovery and selector learning stay on the models above.
    # Pinned, not "gemini-flash-lite-latest": as of 2026-11 that alias 400s
    # ("Request contains an invalid argument") on reasoning_effort="none",
    # which every batched call sends to keep thinking off. 2.5-flash-lite
    # accepts it (checked with scripts/check_light_model.py).
    gemini_light_model: str = "gemini-2.5-flash-lite"
    openai_light_model: str = "gpt-4o-mini"
    anthropic_light_model: str = "claude-haiku-5-5"
    # Used by the semantic recommender (agora/backend/recommender/semantic.py)
    # to embed plans and build user taste profiles. Called through Gemini's
    # OpenAI-compatible endpoint (same pattern as GeminiProvider in llm.py),
    # independent of llm_provider — this is the embedding model specifically.
    embedding_model: str = "gemini-embedding-001"

    # ── CORS ─────────────────────────────────────────────────
    # Comma-separated list of origins allowed to call the API.
    # The bundled UI is served same-origin, so the default only needs the
    # local dev hosts. Add your deployed origin here (or via the CORS_ORIGINS
    # env var) instead of using "*".
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"

    # ── Scraper safety (SSRF / DoS guards) ───────────────────
    # When False (default), the scraper refuses URLs that resolve to private,
    # loopback, link-local or otherwise non-public IP addresses. Set to True
    # only if you deliberately need to scrape hosts on a trusted internal network.
    scraper_allow_private_hosts: bool = False
    # Redirects are followed manually and each hop is re-validated.
    scraper_max_redirects: int = 3
    # Hard cap on a fetched response body, to bound memory on hostile pages.
    scraper_max_bytes: int = 5_000_000

    model_config = {"env_prefix": "", "env_file": ".env"}

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()