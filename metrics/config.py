"""Environment-based model configuration."""

import os
import random
import re
from typing import Any


def _env_prefix(api_name: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", api_name).strip("_").upper()
    return f"TEXTSCULPTOR_{normalized}"


def _split_keys(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def get_default_eval_model() -> str:
    """Return the environment-selected evaluation model name."""
    return os.environ.get("TEXTSCULPTOR_EVAL_MODEL", "gpt-5.2")


def get_api_config(api_name: str) -> dict[str, Any]:
    """Build an Azure OpenAI config from environment variables."""
    prefix = _env_prefix(api_name)

    azure_endpoint = os.environ.get(f"{prefix}_AZURE_ENDPOINT") or os.environ.get("AZURE_OPENAI_ENDPOINT")
    api_version = os.environ.get(f"{prefix}_API_VERSION") or os.environ.get("AZURE_OPENAI_API_VERSION")
    model_name = os.environ.get(f"{prefix}_MODEL_NAME") or os.environ.get("AZURE_OPENAI_MODEL") or api_name
    keys = (
        _split_keys(os.environ.get(f"{prefix}_API_KEYS"))
        or _split_keys(os.environ.get(f"{prefix}_API_KEY"))
        or _split_keys(os.environ.get("AZURE_OPENAI_API_KEYS"))
        or _split_keys(os.environ.get("AZURE_OPENAI_API_KEY"))
    )

    missing = []
    if not azure_endpoint:
        missing.append(f"{prefix}_AZURE_ENDPOINT or AZURE_OPENAI_ENDPOINT")
    if not api_version:
        missing.append(f"{prefix}_API_VERSION or AZURE_OPENAI_API_VERSION")
    if not keys:
        missing.append(f"{prefix}_API_KEYS or AZURE_OPENAI_API_KEYS")
    if missing:
        raise ValueError("Missing model configuration environment variables: " + ", ".join(missing))

    return {
        "provider": "azure_openai",
        "azure_endpoint": azure_endpoint,
        "api_version": api_version,
        "model_name": model_name,
        "keys": keys,
    }


def get_random_api_key(api_name: str) -> str:
    """Return one configured API key for the requested model."""
    return random.choice(get_api_config(api_name)["keys"])


def list_available_apis() -> list[str]:
    """Return the configured default model name."""
    return [get_default_eval_model()]


def check_api_configured(api_name: str) -> bool:
    """Return whether all required environment variables are present."""
    try:
        get_api_config(api_name)
        return True
    except ValueError:
        return False
