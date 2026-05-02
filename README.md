
# YouTube Comment Analyzer

A CPU-friendly Streamlit app for analyzing YouTube comment sections. It fetches comments with `yt-dlp`, cleans and deduplicates them, summarizes common themes with DistilBART, and classifies sentiment with CardiffNLP RoBERTa.

## Features

- Fetch comments from a YouTube URL or video ID.
- Optional metadata lookup through the YouTube Data API.
- Always-on emoji stripping.
- URL removal, whitespace normalization, deduplication, and short-comment filtering.
- Token-aware chunking before summarization.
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
