"""Summarization pipeline for cleaned YouTube comments."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import gc
import re

from config import settings
from utils.chunker import chunk_comments


STOP_WORDS = {
    "about",
    "after",
    "again",
    "also",
    "because",
    "been",
    "being",
    "could",
    "does",
    "doing",
    "from",
    "have",
    "just",
    "like",
    "more",
    "most",
    "much",
    "really",
    "should",
    "some",
    "than",
    "that",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "very",
    "video",
    "want",
    "what",
    "when",
    "where",
    "which",
    "while",
    "with",
    "would",
    "your",
}


def _require_transformers():
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Transformer summarization requires optional dependencies. "
            "Install torch and transformers, then set USE_TRANSFORMERS=true."
        ) from exc
    return torch, AutoModelForSeq2SeqLM, AutoTokenizer


@lru_cache(maxsize=1)
def _tokenizer():
    _, _, auto_tokenizer = _require_transformers()
    return auto_tokenizer.from_pretrained(settings.summarizer_model)


@lru_cache(maxsize=1)
def _model():
    _, auto_model, _ = _require_transformers()
    model = auto_model.from_pretrained(settings.summarizer_model)
    model.eval()
    return model


def _generate_summary(text: str) -> str:
    tokenizer = _tokenizer()
    model = _model()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=settings.chunk_token_limit,
        truncation=True,
    )

    torch, _, _ = _require_transformers()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=settings.summary_max_length,
            min_length=settings.summary_min_length,
            num_beams=4,
            early_stopping=True,
        )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def clear_summarizer_cache() -> None:
    """Release cached transformer objects between heavyweight analysis steps."""
    _model.cache_clear()
    _tokenizer.cache_clear()
    gc.collect()


def _keyword_counts(comments: list[str]) -> Counter[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z']{2,}", " ".join(comments).lower())
    return Counter(word for word in words if word not in STOP_WORDS)


def _extractive_summary(comments: list[str]) -> str:
    counts = _keyword_counts(comments)
    keywords = [word for word, _ in counts.most_common(8)]
    if not keywords:
        return "Viewers left short reactions, but there was not enough repeated wording to form a reliable theme summary."

    scored_comments: list[tuple[int, int, str]] = []
    for index, comment in enumerate(comments):
        words = set(re.findall(r"[a-zA-Z][a-zA-Z']{2,}", comment.lower()))
        score = sum(counts[word] for word in words if word in keywords)
        if score:
            scored_comments.append((score, -index, comment))

    selected = [
        comment
        for _, _, comment in sorted(scored_comments, reverse=True)[:3]
    ]
    topic_text = ", ".join(keywords[:6])
    if not selected:
        return f"Common repeated terms include {topic_text}."

    evidence = " ".join(
        comment if len(comment) <= 220 else f"{comment[:217]}..."
        for comment in selected
    )
    return (
        f"Common themes center on {topic_text}. Representative comments suggest: "
        f"{evidence}"
    )


def summarize_comments(comments: list[str], use_transformers: bool | None = None) -> str:
    if not comments:
        return "No usable comments were found to summarize."

    if not (settings.use_transformers if use_transformers is None else use_transformers):
        return _extractive_summary(comments)

    tokenizer = _tokenizer()
    chunks = chunk_comments(comments, tokenizer=tokenizer)

    partial_summaries: list[str] = []
    for chunk in chunks:
        prompt = f"Summarize the following YouTube comments:\n{chunk}"
        partial_summaries.append(_generate_summary(prompt))

    if len(partial_summaries) == 1:
        return partial_summaries[0]

    combined = "\n".join(partial_summaries)
    return _generate_summary(f"Summarize these comment-section summaries:\n{combined}")
