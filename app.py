"""Streamlit app for analyzing YouTube comment sections."""

from __future__ import annotations

from html import escape
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from wordcloud import WordCloud

from config import settings
from fetch_comments import fetch_comments, fetch_metadata
from sentiment import analyze_sentiment, clear_sentiment_cache
from summarizer import clear_summarizer_cache, summarize_comments
from utils.text_cleaner import clean_comments


st.set_page_config(page_title="YouTube Comment Analyzer", page_icon="play", layout="wide")


SENTIMENT_COLORS = {
    "positive": "#2ca02c",
    "neutral": "#7f7f7f",
    "negative": "#d62728",
}


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 3rem;
            padding-bottom: 3rem;
        }
        .hero-title {
            font-size: clamp(2.6rem, 6vw, 5.2rem);
            line-height: 1;
            font-weight: 800;
            letter-spacing: 0;
            margin-bottom: 0.8rem;
        }
        .hero-copy {
            color: #c8c8d0;
            font-size: 1.1rem;
            max-width: 760px;
            margin-bottom: 1.4rem;
        }
        .section-kicker {
            color: #ff4b4b;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08rem;
            text-transform: uppercase;
            margin-top: 2.4rem;
            margin-bottom: 0.2rem;
        }
        .section-title {
            font-size: 2rem;
            line-height: 1.15;
            font-weight: 760;
            margin-bottom: 0.6rem;
        }
        .muted {
            color: #a9a9b2;
        }
        .summary-box {
            border-left: 4px solid #ff4b4b;
            background: rgba(255, 255, 255, 0.045);
            padding: 1.1rem 1.2rem;
            border-radius: 8px;
            font-size: 1.02rem;
            line-height: 1.65;
        }
        .step-box, .insight-box, .comment-card {
            border: 1px solid rgba(255, 255, 255, 0.12);
            background: rgba(255, 255, 255, 0.035);
            border-radius: 8px;
            padding: 1rem;
            min-height: 100%;
        }
        .step-number {
            color: #ff4b4b;
            font-weight: 800;
            font-size: 0.85rem;
            margin-bottom: 0.3rem;
        }
        .step-title, .insight-title {
            font-weight: 720;
            margin-bottom: 0.35rem;
        }
        .comment-card {
            margin-bottom: 0.65rem;
            line-height: 1.45;
        }
        .nav-note {
            color: #a9a9b2;
            font-size: 0.9rem;
            line-height: 1.45;
        }
        .improvement-card {
            border: 1px solid rgba(255, 255, 255, 0.12);
            background: rgba(255, 255, 255, 0.035);
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: 0.8rem;
            min-height: 8.5rem;
        }
        .improvement-title {
            font-weight: 720;
            margin-bottom: 0.35rem;
        }
        .footer {
            border-top: 1px solid rgba(255, 255, 255, 0.1);
            margin-top: 3rem;
            padding-top: 1.2rem;
            color: #a9a9b2;
            font-size: 0.95rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_metric(value: int | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:,}"


def render_section_header(kicker: str, title: str, copy: str | None = None) -> None:
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if copy:
        st.markdown(f'<div class="muted">{copy}</div>', unsafe_allow_html=True)


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-title">YouTube Comment Analyzer</div>
        <div class="hero-copy">
        Turn a noisy comment section into a readable creator brief: key themes,
        sentiment trends, representative reactions, and frequent terms.
        </div>
        """,
        unsafe_allow_html=True,
    )

    steps = st.columns(3)
    step_data = [
        ("01", "Paste URL", "Add any public YouTube video link or video ID."),
        ("02", "Analyze comments", "Fetch, clean, summarize, and classify audience reactions."),
        ("03", "Review insights", "Scan the summary, charts, examples, and word cloud."),
    ]
    for column, (number, title, copy) in zip(steps, step_data, strict=False):
        with column:
            st.markdown(
                f"""
                <div class="step-box">
                    <div class="step-number">{number}</div>
                    <div class="step-title">{title}</div>
                    <div class="muted">{copy}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_wordcloud(comments: list[str]) -> None:
    if not comments:
        return
    cloud = WordCloud(width=1200, height=500, background_color="white").generate(
        " ".join(comments)
    )
    st.image(cloud.to_array(), use_container_width=True)


def render_video_overview(metadata: Any, raw_count: int, clean_count: int) -> None:
    render_section_header(
        "Video Overview",
        metadata.title,
        f"{metadata.channel} | Video ID: {metadata.video_id}",
    )

    thumb_url = f"https://img.youtube.com/vi/{metadata.video_id}/hqdefault.jpg"
    image_col, metric_col = st.columns([1, 2])

    with image_col:
        st.image(thumb_url, use_container_width=True)

    with metric_col:
        metric_cols = st.columns(4)
        metric_cols[0].metric("Fetched", format_metric(raw_count))
        metric_cols[1].metric("Usable", format_metric(clean_count))
        metric_cols[2].metric("Views", format_metric(metadata.view_count))
        metric_cols[3].metric("Comments", format_metric(metadata.comment_count))
        st.caption(
            "Title, channel, views, and official comment count require a YouTube API key."
        )


def render_summary_section(
    summary: str | None,
    summary_error: Exception | None,
    cleaned_comments: list[str],
    use_transformers: bool,
) -> None:
    render_section_header(
        "Summary",
        "What viewers are saying",
        "A compact paragraph summary, followed by the cleaned comments used as evidence.",
    )

    if summary_error:
        st.error(f"Summary failed: {summary_error}")
    else:
        if use_transformers:
            summary_note = (
                "Note: the current summarization model is a baseline CPU-friendly "
                "model. It may miss nuance, and future versions will use "
                "fine-tuning or improved models for better YouTube-specific "
                "summaries. Supports english comments only."
            )
        else:
            summary_note = (
                "Note: cloud-safe mode uses lightweight keyword extraction to "
                "avoid hosted memory limits. Transformer mode can be enabled "
                "locally with enough RAM. Supports english comments only."
            )
        st.markdown(
            f'<div class="summary-box">{escape(summary or "")}</div>',
            unsafe_allow_html=True,
        )
        st.caption(summary_note)

    with st.expander("View extracted cleaned comments", expanded=False):
        st.dataframe(
            pd.DataFrame({"comment": cleaned_comments}),
            use_container_width=True,
            hide_index=True,
        )


def render_comment_examples(title: str, comments: list[str]) -> None:
    st.markdown(f"**{title}**")
    if not comments:
        st.caption("No examples available yet.")
        return

    for comment in comments[:3]:
        st.markdown(
            f'<div class="comment-card">{escape(comment)}</div>',
            unsafe_allow_html=True,
        )


def render_sentiment_section(
    sentiment: dict[str, Any] | None,
    error: Exception | None,
    use_transformers: bool,
) -> None:
    render_section_header(
        "Sentiment",
        "How the audience feels",
        "Charts show the emotional split across cleaned comments. Examples give a quick read on what is driving the mood.",
    )

    if error:
        st.error(f"Sentiment analysis failed: {error}")
        return

    if sentiment is None:
        st.warning("No sentiment data was generated.")
        return

    counts = sentiment["counts"]
    percentages = sentiment["percentages"]
    chart_data = pd.DataFrame(
        {
            "sentiment": list(counts.keys()),
            "count": list(counts.values()),
            "percentage": [percentages[label] for label in counts.keys()],
        }
    )

    chart_col, explanation_col = st.columns([1.25, 1])
    with chart_col:
        donut = px.pie(
            chart_data,
            names="sentiment",
            values="count",
            hole=0.45,
            color="sentiment",
            color_discrete_map=SENTIMENT_COLORS,
        )
        donut.update_layout(margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(donut, use_container_width=True)

        bar = px.bar(
            chart_data,
            x="sentiment",
            y="count",
            color="sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            text="count",
        )
        bar.update_layout(showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(bar, use_container_width=True)

    with explanation_col:
        top_label = max(percentages, key=percentages.get)
        sentiment_mode_note = (
            "This run used the transformer sentiment model."
            if use_transformers
            else "This run used the memory-light lexicon scorer."
        )
        st.markdown(
            f"""
            <div class="insight-box">
                <div class="insight-title">Sentiment read</div>
                <div class="muted">
                The largest share is <b>{top_label}</b> at
                <b>{percentages[top_label]}%</b>. The donut emphasizes percentage
                split, while the bar chart shows the raw number of comments behind
                each label. {sentiment_mode_note}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        metric_cols = st.columns(3)
        metric_cols[0].metric("Positive", f"{percentages['positive']}%")
        metric_cols[1].metric("Neutral", f"{percentages['neutral']}%")
        metric_cols[2].metric("Negative", f"{percentages['negative']}%")

        examples = sentiment["examples"]
        render_comment_examples("Top positive comments", examples["positive"])
        render_comment_examples("Top critical comments", examples["negative"])


def render_wordcloud_section(comments: list[str]) -> None:
    render_section_header(
        "Word Cloud",
        "Terms that keep showing up",
        "Larger words appeared more often after cleaning links, duplicates, and very short comments.",
    )
    render_wordcloud(comments)


def render_future_improvements_section() -> None:
    render_section_header(
        "Roadmap",
        "Future improvements",
        "Ideas that can make the analyzer more useful, faster, and more creator-focused.",
    )

    improvements = [
        (
            "Richer comment fetching",
            "Choose top, newest, or reply-aware fetching; add retries and clearer errors for disabled comments.",
        ),
        (
            "YouTube metadata",
            "Use an API key to show title, channel, thumbnail, views, likes, publish date, and official comment count.",
        ),
        (
            "Smarter cleaning",
            "Detect spam, remove copied phrases, optionally preserve emojis, and add language detection.",
        ),
        (
            "Better summaries",
            "Split output into what viewers liked, complaints, requests, repeated topics, and creator takeaways.",
        ),
        (
            "Sentiment detail",
            "Show confidence scores, neutral examples, critical feedback highlights, and sentiment over time.",
        ),
        (
            "Export options",
            "Download the report, cleaned comments, summary, charts, or sentiment results as files.",
        ),
        (
            "Performance",
            "Cache fetched comments and model outputs; add fast and detailed analysis modes.",
        ),
        (
            "Advanced analysis",
            "Add topic clustering, question detection, feature requests, toxicity checks, and keyword search.",
        ),
    ]

    columns = st.columns(2)
    for index, (title, copy) in enumerate(improvements):
        with columns[index % 2]:
            st.markdown(
                (
                    '<div class="improvement-card">'
                    f'<div class="improvement-title">{escape(title)}</div>'
                    f'<div class="muted">{escape(copy)}</div>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )


def render_results_tabs(
    metadata: Any,
    raw_comments: list[str],
    cleaned_comments: list[str],
    summary: str | None,
    summary_error: Exception | None,
    sentiment: dict[str, Any] | None,
    sentiment_error: Exception | None,
    use_transformers: bool,
) -> None:
    overview_tab, summary_tab, sentiment_tab, wordcloud_tab, roadmap_tab = st.tabs(
        [
            "Overview",
            "Summary & Comments",
            "Sentiment",
            "Word Cloud",
            "Future Improvements",
        ]
    )

    with overview_tab:
        render_video_overview(metadata, len(raw_comments), len(cleaned_comments))

    with summary_tab:
        render_summary_section(summary, summary_error, cleaned_comments, use_transformers)

    with sentiment_tab:
        render_sentiment_section(sentiment, sentiment_error, use_transformers)

    with wordcloud_tab:
        render_wordcloud_section(cleaned_comments)

    with roadmap_tab:
        render_future_improvements_section()


def render_footer() -> None:
    st.markdown(
        """
        <div class="footer">
        YouTube metadata is optional. To enable title, channel, views, and official
        comment count, create a YouTube Data API v3 key in Google Cloud Console and
        add it to <code>.env</code> as <code>YOUTUBE_API_KEY</code>. GitHub repo link:
        https://github.com/srikarthik2003/Youtube-comment-analyzer.
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    apply_styles()
    render_hero()

    with st.sidebar:
        st.header("Settings")
        default_max_comments = min(max(settings.max_comments, 50), 300)
        max_comments = st.slider("Comments to fetch", 50, 300, default_max_comments, 25)
        min_chars = st.slider("Minimum comment length", 3, 50, settings.min_comment_chars)
        use_transformers = st.checkbox(
            "Use local transformer models",
            value=settings.use_transformers,
            help=(
                "Uses more memory for DistilBART and RoBERTa. Leave off on "
                "Streamlit Cloud unless the app has enough resources."
            ),
        )
        st.divider()
        st.header("Navigation")
        st.markdown(
            """
            <div class="nav-note">
            After analysis, use the result tabs to move between Overview,
            Summary, Sentiment, Word Cloud, and Future Improvements.
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_header(
        "Analyze",
        "Start with a YouTube video",
        "Paste a public video URL or ID. The hosted default uses memory-light analysis; local transformer models are optional.",
    )
    video_input = st.text_input("YouTube URL or video ID")
    analyze = st.button("Analyze", type="primary", disabled=not video_input.strip())

    if not analyze:
        render_footer()
        return

    try:
        with st.spinner("Fetching comments..."):
            metadata = fetch_metadata(video_input)
            raw_comments = fetch_comments(video_input, max_comments=max_comments)

        cleaned_comments = clean_comments(raw_comments, min_chars=min_chars)

        if not cleaned_comments:
            render_video_overview(metadata, len(raw_comments), len(cleaned_comments))
            st.warning("No usable comments were found after cleaning.")
            render_footer()
            return

        summary = None
        summary_error = None
        with st.spinner("Summarizing comment themes..."):
            try:
                if use_transformers:
                    clear_sentiment_cache()
                summary = summarize_comments(cleaned_comments, use_transformers=use_transformers)
            except Exception as exc:
                summary_error = exc

        sentiment = None
        sentiment_error = None
        with st.spinner("Analyzing sentiment..."):
            try:
                if use_transformers:
                    clear_summarizer_cache()
                sentiment = analyze_sentiment(
                    cleaned_comments, use_transformers=use_transformers
                )
            except Exception as exc:
                sentiment_error = exc

        render_results_tabs(
            metadata,
            raw_comments,
            cleaned_comments,
            summary,
            summary_error,
            sentiment,
            sentiment_error,
            use_transformers,
        )
        render_footer()

    except Exception as exc:
        st.error(str(exc))
        render_footer()


if __name__ == "__main__":
    main()
