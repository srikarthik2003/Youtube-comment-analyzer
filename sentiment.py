"""Sentiment analysis for YouTube comments."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

from transformers import AutoTokenizer, pipeline

from config import settings


LABEL_MAP = {
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "positive": "positive",
}


@lru_cache(maxsize=1)
def _tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(settings.sentiment_model)
    tokenizer.model_max_length = min(tokenizer.model_max_length, 512)
    return tokenizer


@lru_cache(maxsize=1)
def _sentiment_pipeline():
    return pipeline(
        "sentiment-analysis",
        model=settings.sentiment_model,
        tokenizer=_tokenizer(),
        device=settings.device,
    )


def analyze_sentiment(comments: list[str]) -> dict[str, object]:
    if not comments:
        return {
            "counts": {"positive": 0, "neutral": 0, "negative": 0},
            "percentages": {"positive": 0.0, "neutral": 0.0, "negative": 0.0},
            "examples": {"positive": [], "neutral": [], "negative": []},
        }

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
