
# YouTube Comment Analyzer

A Streamlit app for analyzing YouTube comment sections. It fetches comments with `yt-dlp`, cleans and deduplicates them, summarizes common themes, and classifies sentiment. The hosted default is memory-light for Streamlit Cloud; optional local transformer models can be enabled when enough RAM is available.

## Features

- Fetch comments from a YouTube URL or video ID.
- Optional metadata lookup through the YouTube Data API.
- Always-on emoji stripping.
- URL removal, whitespace normalization, deduplication, and short-comment filtering.
- Memory-light keyword summary by default.
- Optional token-aware transformer summarization.
- Sentiment counts, percentages, examples, charting, and word cloud.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

`YOUTUBE_API_KEY` is optional. Without it, the app still fetches comments through `yt-dlp`, but metadata fields may show as unknown.

## Run

```powershell
streamlit run app.py
```

## Configuration

Environment variables are loaded from `.env`:

- `YOUTUBE_API_KEY`
- `USE_TRANSFORMERS` (`false` by default for Streamlit Cloud)
- `SUMMARIZER_MODEL`
- `SENTIMENT_MODEL`
- `MAX_COMMENTS`
- `MIN_COMMENT_CHARS`
- `CHUNK_TOKEN_LIMIT`
- `SUMMARY_MAX_LENGTH`
- `SUMMARY_MIN_LENGTH`
- `SENTIMENT_BATCH_SIZE`
- `TRANSFORMERS_DEVICE`

Use `TRANSFORMERS_DEVICE=-1` for CPU.

Transformer mode is optional. To use DistilBART summarization and CardiffNLP RoBERTa sentiment locally, install the extra ML dependencies and set `USE_TRANSFORMERS=true`:

```powershell
pip install torch transformers sentencepiece
```
