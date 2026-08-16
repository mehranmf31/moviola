"""Small shared helpers for the scripts in this folder: repo paths, env
loading, the SQLite connection, and the OpenRouter (LLM) client."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "questions.db"
ENV_PATH = REPO_ROOT / ".env.local"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def require_env(key: str) -> str:
    """Load `.env.local` and return `key`, exiting with a hint if it's unset."""
    load_dotenv(ENV_PATH)
    value = os.environ.get(key)
    if not value:
        print(f"{key} is not set. Add it to .env.local.", file=sys.stderr)
        sys.exit(1)
    return value


def connect_db(*, foreign_keys: bool = False) -> sqlite3.Connection:
    db = sqlite3.connect(DB_PATH, isolation_level=None, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode = WAL")
    if foreign_keys:
        db.execute("PRAGMA foreign_keys = ON")
    return db


def llm_client(timeout: float = 180.0, max_retries: int = 2) -> AsyncOpenAI:
    """OpenAI-compatible client pointed at OpenRouter.

    The SDK default timeout is 10 minutes, long enough that one hung request
    looks like a hung script. Reasoning models need 30-60s per question here,
    so 3 minutes is generous without being invisible."""
    return AsyncOpenAI(
        api_key=require_env("OPENROUTER_API_KEY"),
        base_url=OPENROUTER_BASE_URL,
        timeout=timeout,
        max_retries=max_retries,
    )


async def complete_json(
    client: AsyncOpenAI,
    *,
    model: str,
    schema: dict[str, Any],
    messages: list[dict[str, str]],
    temperature: float | None = None,
) -> tuple[dict[str, Any], str]:
    """Structured-output completion. Returns `(parsed_json, raw_completion_json)`.

    `temperature=None` omits the parameter entirely. That matters on OpenRouter:
    combined with `require_parameters`, sending `temperature` to a reasoning
    model that has no temperature knob (e.g. claude-sonnet-5, gpt-5.1) matches
    no provider and fails with a 404."""
    extra: dict[str, Any] = {}
    if temperature is not None:
        extra["temperature"] = temperature

    completion = await client.chat.completions.create(
        model=model,
        messages=messages,  # type: ignore[arg-type]
        **extra,
        response_format={"type": "json_schema", "json_schema": schema},
        # OpenRouter provider passthrough — routes only to providers that
        # actually honor structured outputs. `extra_body` is the openai SDK's
        # escape hatch for non-standard fields.
        extra_body={"provider": {"require_parameters": True}},
    )
    content = completion.choices[0].message.content
    if not content:
        raise RuntimeError(f"empty completion from {model}")
    return json.loads(content), completion.model_dump_json()
