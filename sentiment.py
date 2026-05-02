"""Sentiment analysis for YouTube comments."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import gc
import re

from config import settings


LABEL_MAP = {
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "positive": "positive",
}


POSITIVE_WORDS = {
    "amazing",
    "awesome",
    "best",
    "better",
    "cool",
    "enjoy",
    "excellent",
    "favorite",
    "fun",
    "good",
    "great",
    "helpful",
    "interesting",
    "like",
    "liked",
    "love",
    "loved",
    "nice",
    "perfect",
    "thanks",
    "thank",
    "useful",
    "wow",
}

NEGATIVE_WORDS = {
    "awful",
    "bad",
    "boring",
    "broken",
    "confusing",
    "disappointed",
    "dislike",
    "dumb",
    "fake",
    "hate",
    "hated",
    "issue",
    "problem",
    "sad",
    "scam",
    "terrible",
    "trash",
    "useless",
    "waste",
    "worse",
    "worst",
    "wrong",
}


def _require_transformers():
    try:
        from transformers import AutoTokenizer, pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Transformer sentiment requires optional dependencies. "
            "Install torch and transformers, then set USE_TRANSFORMERS=true."
        ) from exc
    return AutoTokenizer, pipeline


@lru_cache(maxsize=1)
def _tokenizer():
    auto_tokenizer, _ = _require_transformers()
    tokenizer = auto_tokenizer.from_pretrained(settings.sentiment_model)
    tokenizer.model_max_length = min(tokenizer.model_max_length, 512)
    return tokenizer


@lru_cache(maxsize=1)
def _sentiment_pipeline():
    _, sentiment_pipeline = _require_transformers()
    return sentiment_pipeline(
        "sentiment-analysis",
        model=settings.sentiment_model,
        tokenizer=_tokenizer(),
        device=settings.device,
    )


def clear_sentiment_cache() -> None:
    """Release cached transformer objects before another heavyweight step."""
    _sentiment_pipeline.cache_clear()
    _tokenizer.cache_clear()
    gc.collect()


def _empty_result() -> dict[str, object]:
    return {
        "counts": {"positive": 0, "neutral": 0, "negative": 0},
        "percentages": {"positive": 0.0, "neutral": 0.0, "negative": 0.0},
        "examples": {"positive": [], "neutral": [], "negative": []},
    }


def _lexicon_sentiment(comments: list[str]) -> dict[str, object]:
    counts: Counter[str] = Counter()
    scored_examples: dict[str, list[tuple[int, str]]] = {
        "positive": [],
        "neutral": [],
        "negative": [],
    }

    for comment in comments:
        words = re.findall(r"[a-zA-Z][a-zA-Z']{2,}", comment.lower())
        positive_score = sum(1 for word in words if word in POSITIVE_WORDS)
        negative_score = sum(1 for word in words if word in NEGATIVE_WORDS)
        score = positive_score - negative_score
        if score > 0:
            label = "positive"
        elif score < 0:
            label = "negative"
        else:
            label = "neutral"
        counts[label] += 1
        scored_examples[label].append((abs(score), comment))

    total = sum(counts.values()) or 1
    percentages = {
        label: round((counts[label] / total) * 100, 1)
        for label in ("positive", "neutral", "negative")
    }

    return {
        "counts": {label: counts[label] for label in ("positive", "neutral", "negative")},
        "percentages": percentages,
        "examples": {
            label: [
                comment
                for _, comment in sorted(scored_examples[label], reverse=True)[:3]
            ]
            for label in ("positive", "neutral", "negative")
        },
    }


def analyze_sentiment(
    comments: list[str], use_transformers: bool | None = None
) -> dict[str, object]:
    if not comments:
        return _empty_result()

    if not (settings.use_transformers if use_transformers is None else use_transformers):
        return _lexicon_sentiment(comments)

    classifier = _sentiment_pipeline()
    predictions = classifier(
        comments,
        batch_size=settings.sentiment_batch_size,
        truncation=True,
        max_length=_tokenizer().model_max_length,
    )

    counts: Counter[str] = Counter()
    scored_examples: dict[str, list[tuple[float, str]]] = {
        "positive": [],
        "neutral": [],
        "negative": [],
    }

    for comment, prediction in zip(comments, predictions, strict=False):
        label = LABEL_MAP.get(prediction["label"], prediction["label"].lower())
        counts[label] += 1
        if label in scored_examples:
            scored_examples[label].append((prediction["score"], comment))

    total = sum(counts.values()) or 1
    percentages = {
        label: round((counts[label] / total) * 100, 1)
        for label in ("positive", "neutral", "negative")
    }

    return {
        "counts": {label: counts[label] for label in ("positive", "neutral", "negative")},
        "percentages": percentages,
        "examples": {
            label: [
                comment
                for _, comment in sorted(scored_examples[label], reverse=True)[:3]
            ]
            for label in ("positive", "neutral", "negative")
        },
    }
