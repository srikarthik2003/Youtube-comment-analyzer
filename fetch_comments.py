"""Fetch YouTube comments and metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlparse

import yt_dlp
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from config import settings


YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


@dataclass(frozen=True)
class VideoMetadata:
    video_id: str
    title: str = "Unknown title"
    channel: str = "Unknown channel"
    comment_count: int | None = None
    view_count: int | None = None
    like_count: int | None = None


def extract_video_id(value: str) -> str:
    candidate = value.strip()
    if YOUTUBE_ID_RE.match(candidate):
        return candidate

    parsed = urlparse(candidate)
    host = parsed.netloc.lower()

    if "youtu.be" in host:
        video_id = parsed.path.strip("/").split("/")[0]
    elif "youtube.com" in host:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        elif parsed.path.startswith("/shorts/") or parsed.path.startswith("/embed/"):
            video_id = parsed.path.strip("/").split("/")[1]
        else:
            video_id = ""
    else:
        video_id = ""

    if not YOUTUBE_ID_RE.match(video_id):
        raise ValueError("Enter a valid YouTube video URL or 11-character video ID.")
    return video_id


def fetch_comments(video_url_or_id: str, max_comments: int | None = None) -> list[str]:
    video_id = extract_video_id(video_url_or_id)
    url = f"https://www.youtube.com/watch?v={video_id}"
    limit = max_comments or settings.max_comments

    ydl_opts: dict[str, Any] = {
        "extract_flat": False,
        "getcomments": True,
        "quiet": True,
        "skip_download": True,
        "max_comments": [limit, limit, 0, 0],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    comments = []
    for item in info.get("comments") or []:
        text = item.get("text") or item.get("html")
        if text:
            comments.append(text)

    return comments[:limit]


def fetch_metadata(video_url_or_id: str) -> VideoMetadata:
    video_id = extract_video_id(video_url_or_id)

    if not settings.youtube_api_key:
        return VideoMetadata(video_id=video_id)

    try:
        youtube = build("youtube", "v3", developerKey=settings.youtube_api_key)
        response = (
            youtube.videos()
            .list(part="snippet,statistics", id=video_id)
            .execute()
        )
    except HttpError:
        return VideoMetadata(video_id=video_id)

    items = response.get("items", [])
    if not items:
        return VideoMetadata(video_id=video_id)

    item = items[0]
    snippet = item.get("snippet", {})
    stats = item.get("statistics", {})

    def to_int(value: str | None) -> int | None:
        try:
            return int(value) if value is not None else None
        except ValueError:
            return None

    return VideoMetadata(
        video_id=video_id,
        title=snippet.get("title", "Unknown title"),
        channel=snippet.get("channelTitle", "Unknown channel"),
        comment_count=to_int(stats.get("commentCount")),
        view_count=to_int(stats.get("viewCount")),
        like_count=to_int(stats.get("likeCount")),
    )
