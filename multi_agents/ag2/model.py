"""Resolve the AG2 task's implicit model without changing gateway defaults."""

import os

from gpt_researcher.config.config import Config


DEFAULT_OPENAI_MODEL = "gpt-6-luna"
LEGACY_TASK_MODEL = "gpt-4o"
_OPENAI_API_BASE = "https://api.openai.com/v1"


def default_task_model() -> str:
    config = Config()
    llm_kwargs = config.llm_kwargs or {}
    # The editor and writer route via SMART_LLM's provider. Only replace the
    # default for the native OpenAI route, where the retirement applies.
    routes = (
        os.getenv("OPENAI_BASE_URL"),
        os.getenv("OPENAI_API_BASE"),
        llm_kwargs.get("openai_api_base"),
        llm_kwargs.get("base_url"),
    )
    if config.smart_llm_provider == "openai" and all(
        not url or str(url).rstrip("/") == _OPENAI_API_BASE for url in routes
    ):
        return DEFAULT_OPENAI_MODEL
    return LEGACY_TASK_MODEL
