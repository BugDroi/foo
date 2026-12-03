"""Shared Gemini API configuration for the C branch and helper scripts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

_env_loaded = False


def load_env() -> None:
    """Load .env from the project root once, without overriding real env vars."""
    global _env_loaded
    if _env_loaded:
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        _env_loaded = True
        return
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    _env_loaded = True


def get_api_key() -> Optional[str]:
    load_env()
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def require_api_key() -> str:
    key = get_api_key()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY が設定されていません。"
            f"{PROJECT_ROOT / '.env'} に GEMINI_API_KEY=... を追加するか、"
            "環境変数 GEMINI_API_KEY を設定してください。"
        )
    return key


def get_model() -> str:
    load_env()
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)


def get_base_url() -> str:
    load_env()
    return os.environ.get("GEMINI_BASE_URL", DEFAULT_BASE_URL)


def make_client(timeout: float = 60.0):
    """Create an OpenAI client pointed at Gemini's OpenAI-compatible API."""
    from openai import OpenAI

    return OpenAI(
        api_key=require_api_key(),
        base_url=get_base_url(),
        timeout=timeout,
    )
