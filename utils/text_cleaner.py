"""Comment cleaning utilities."""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Iterable

from config import settings


URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")


def strip_emoji(text: str) -> str:
    """Remove emoji and pictographic symbols while keeping normal text intact."""
    return "".join(
        char
        for char in text
        if not (
            unicodedata.category(char) in {"So", "Sk"}
            or "\U0001f000" <= char <= "\U0010ffff"
        )
    )


def normalize_comment(text: str) -> str:
    text = html.unescape(text or "")
    text = URL_RE.sub("", text)
    if settings.strip_emoji:
        text = strip_emoji(text)
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def _similarity_key(text: str) -> str:
    text = text.casefold()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def clean_comments(
    comments: Iterable[str],
    min_chars: int | None = None,
) -> list[str]:
    """Normalize, deduplicate, and drop comments too short to add signal."""
    min_length = settings.min_comment_chars if min_chars is None else min_chars
    cleaned: list[str] = []
    seen: set[str] = set()

    for raw_comment in comments:
        comment = normalize_comment(raw_comment)
        if len(comment) < min_length:
            continue

        key = _similarity_key(comment)
        if not key or key in seen:
            continue

        seen.add(key)
        cleaned.append(comment)

    return cleaned
