"""Application configuration for the YouTube comment analyzer."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    youtube_api_key: str | None = os.getenv("YOUTUBE_API_KEY")
    summarizer_model: str = os.getenv(
        "SUMMARIZER_MODEL", "sshleifer/distilbart-cnn-12-6"
    )
    sentiment_model: str = os.getenv(
        "SENTIMENT_MODEL", "cardiffnlp/twitter-roberta-base-sentiment"
    )
    use_transformers: bool = _env_bool("USE_TRANSFORMERS", False)
    max_comments: int = _env_int("MAX_COMMENTS", 200)
    min_comment_chars: int = _env_int("MIN_COMMENT_CHARS", 8)
    max_duplicate_ratio: float = _env_float("MAX_DUPLICATE_RATIO", 0.92)
    chunk_token_limit: int = _env_int("CHUNK_TOKEN_LIMIT", 900)
    summary_max_length: int = _env_int("SUMMARY_MAX_LENGTH", 180)
    summary_min_length: int = _env_int("SUMMARY_MIN_LENGTH", 40)
    sentiment_batch_size: int = _env_int("SENTIMENT_BATCH_SIZE", 16)
    device: int = _env_int("TRANSFORMERS_DEVICE", -1)
    strip_emoji: bool = True


settings = Settings()
