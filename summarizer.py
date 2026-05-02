"""Summarization pipeline for cleaned YouTube comments."""

from __future__ import annotations

from functools import lru_cache

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import settings
from utils.chunker import chunk_comments


@lru_cache(maxsize=1)
def _tokenizer():
    return AutoTokenizer.from_pretrained(settings.summarizer_model)


@lru_cache(maxsize=1)
def _model():
    model = AutoModelForSeq2SeqLM.from_pretrained(settings.summarizer_model)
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

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=settings.summary_max_length,
            min_length=settings.summary_min_length,
            num_beams=4,
            early_stopping=True,
        )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def summarize_comments(comments: list[str]) -> str:
    if not comments:
        return "No usable comments were found to summarize."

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
