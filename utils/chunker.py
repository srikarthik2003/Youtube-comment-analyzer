"""Token-aware text chunking for transformer summarization."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from config import settings


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()) * 4 // 3)


def _token_count(text: str, tokenizer: Any | None) -> int:
    if tokenizer is None:
        return estimate_tokens(text)
    return len(tokenizer.encode(text, add_special_tokens=False))


def chunk_comments(
    comments: Iterable[str],
    tokenizer: Any | None = None,
    token_limit: int | None = None,
) -> list[str]:
    """Group comments into chunks that fit the summarizer context budget."""
    limit = token_limit or settings.chunk_token_limit
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for comment in comments:
        line = f"- {comment}"
        line_tokens = _token_count(line, tokenizer)

        if current and current_tokens + line_tokens > limit:
            chunks.append("\n".join(current))
            current = []
            current_tokens = 0

        if line_tokens > limit:
            words = comment.split()
            rough_word_limit = max(20, limit * 3 // 4)
            for start in range(0, len(words), rough_word_limit):
                chunks.append("- " + " ".join(words[start : start + rough_word_limit]))
            continue

        current.append(line)
        current_tokens += line_tokens

    if current:
        chunks.append("\n".join(current))

    return chunks
