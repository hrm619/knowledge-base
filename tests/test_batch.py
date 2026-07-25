from typing import Any
from unittest.mock import patch

import chromadb
import pytest

from knowledge_base.batch import (
    fetch_channel_urls,
    run_batch,
    _resolve_content_tag,
)
from knowledge_base.config import Settings
from knowledge_base.db import get_kb_connection, migrate_kb
from knowledge_base.sources import (
    ArticleEntry,
    ChannelEntry,
    DomainConfig,
    FileEntry,
    SourcesConfig,
)


@pytest.fixture
def batch_settings():
    return Settings(
        openai_api_key="test-key",
        kb_db_path=":memory:",
        chroma_persist_dir="",
        chunk_size=500,
        chunk_overlap=50,
        chunk_tolerance=50,
    )


@pytest.fixture
def batch_kb_conn():
    conn = get_kb_connection(":memory:")
    migrate_kb(conn)
    return conn


@pytest.fixture
def batch_chroma():
    return chromadb.Client()


def _make_config(channels=None, files=None, articles=None):
    return SourcesConfig(
        domains={
            "fantasy_football": DomainConfig(
                season=2025,
                default_content_tag="preview",
                channels=channels or [],
                files=files or [],
                articles=articles or [],
            )
        }
    )


def _make_channel(**overrides):
    defaults = {
        "name": "Test Channel",
        "url": "https://www.youtube.com/@test",
        "analyst": "test",
        "trust_tier": "core",
        "cutoff": "2024-12-01",
        "content_tag": "",
    }
    defaults.update(overrides)
    return ChannelEntry(**defaults)


def _make_file(**overrides):
    defaults: dict[str, Any] = {
        "path": "test.txt",
        "analyst": "test",
        "trust_tier": "core",
        "title": "Test File",
        "published_at": "2025-01-01",
        "content_tag": "",
    }
    defaults.update(overrides)
    return FileEntry(**defaults)


@patch("yt_transcriber.channels.fetch_recent_videos")
def test_fetch_channel_urls(mock_fetch):
    mock_fetch.return_value = ["https://youtube.com/watch?v=a", "https://youtube.com/watch?v=b"]
    channel = _make_channel(cutoff="2024-12-01")
    urls = fetch_channel_urls(channel)
    assert len(urls) == 2
    mock_fetch.assert_called_once()
    # Verify cutoff was parsed correctly
    call_args = mock_fetch.call_args
    assert call_args[0][0] == channel.url
    assert call_args[0][1].year == 2024
    assert call_args[0][1].month == 12


def test_dry_run_returns_results_without_api_calls(
    batch_settings,
    batch_kb_conn,
    batch_chroma,
    mock_openai_client,
):
    config = _make_config(
        channels=[_make_channel()],
        files=[_make_file()],
    )
    results = run_batch(
        config=config,
        domain_filter=None,
        settings=batch_settings,
        kb_conn=batch_kb_conn,
        chroma_client=batch_chroma,
        openai_client=mock_openai_client,
        dry_run=True,
    )
    assert len(results) == 2
    assert all(r.status == "dry_run" for r in results)
    assert results[0].channel_name == "Test Channel"
    assert results[1].channel_name is None  # file entry


@patch("knowledge_base.batch.ingest_url")
@patch("knowledge_base.batch.fetch_channel_urls")
def test_run_batch_processes_channels(
    mock_fetch,
    mock_ingest,
    batch_settings,
    batch_kb_conn,
    batch_chroma,
    mock_openai_client,
):
    mock_fetch.return_value = ["https://youtube.com/watch?v=a"]
    mock_ingest.return_value = "content-id-1"
    # Simulate sync record
    batch_kb_conn.execute(
        "INSERT INTO vector_sync VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("content-id-1", "fantasy_football", 5, "test", 500, "2026-01-01", "success"),
    )
    batch_kb_conn.commit()

    config = _make_config(channels=[_make_channel()])
    results = run_batch(
        config=config,
        domain_filter=None,
        settings=batch_settings,
        kb_conn=batch_kb_conn,
        chroma_client=batch_chroma,
        openai_client=mock_openai_client,
    )
    assert len(results) == 1
    assert results[0].status == "ingested"
    assert results[0].chunks == 5
    mock_ingest.assert_called_once()
    # Channels must defer the season to per-video derivation, even though this
    # domain declares 2025 — a feed publishes across season boundaries.
    assert mock_ingest.call_args.kwargs["season"] is None


@patch("knowledge_base.batch.ingest_url")
@patch("knowledge_base.batch.fetch_channel_urls")
def test_run_batch_continues_on_failure(
    mock_fetch,
    mock_ingest,
    batch_settings,
    batch_kb_conn,
    batch_chroma,
    mock_openai_client,
):
    mock_fetch.return_value = ["https://youtube.com/watch?v=a", "https://youtube.com/watch?v=b"]
    mock_ingest.side_effect = [RuntimeError("transcription failed"), "content-id-2"]
    batch_kb_conn.execute(
        "INSERT INTO vector_sync VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("content-id-2", "fantasy_football", 3, "test", 500, "2026-01-01", "success"),
    )
    batch_kb_conn.commit()

    config = _make_config(channels=[_make_channel()])
    results = run_batch(
        config=config,
        domain_filter=None,
        settings=batch_settings,
        kb_conn=batch_kb_conn,
        chroma_client=batch_chroma,
        openai_client=mock_openai_client,
    )
    assert len(results) == 2
    assert results[0].status == "failed"
    assert results[0].error is not None and "transcription failed" in results[0].error
    assert results[1].status == "ingested"


def test_domain_filter(
    batch_settings,
    batch_kb_conn,
    batch_chroma,
    mock_openai_client,
):
    config = SourcesConfig(
        domains={
            "fantasy_football": DomainConfig(season=2025, channels=[], files=[]),
            "nfl_betting": DomainConfig(
                season=2025,
                channels=[_make_channel()],
                files=[],
            ),
        }
    )
    results = run_batch(
        config=config,
        domain_filter="fantasy_football",
        settings=batch_settings,
        kb_conn=batch_kb_conn,
        chroma_client=batch_chroma,
        openai_client=mock_openai_client,
        dry_run=True,
    )
    # Only fantasy_football domain processed (0 sources), nfl_betting skipped
    assert len(results) == 0


def test_resolve_content_tag():
    assert _resolve_content_tag("evergreen", "preview") == "evergreen"
    assert _resolve_content_tag("", "preview") == "preview"
    assert _resolve_content_tag("", "") == ""


@patch("knowledge_base.batch.ingest_file")
def test_run_batch_processes_files(
    mock_ingest,
    batch_settings,
    batch_kb_conn,
    batch_chroma,
    mock_openai_client,
    tmp_path,
):
    f = tmp_path / "article.txt"
    f.write_text("Test content")

    mock_ingest.return_value = "content-id-f1"
    batch_kb_conn.execute(
        "INSERT INTO vector_sync VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("content-id-f1", "fantasy_football", 3, "test", 500, "2026-01-01", "success"),
    )
    batch_kb_conn.commit()

    config = _make_config(files=[_make_file(path=str(f))])
    results = run_batch(
        config=config,
        domain_filter=None,
        settings=batch_settings,
        kb_conn=batch_kb_conn,
        chroma_client=batch_chroma,
        openai_client=mock_openai_client,
    )
    assert len(results) == 1
    assert results[0].status == "ingested"
    mock_ingest.assert_called_once()


def _make_article(**overrides):
    defaults: dict[str, Any] = {
        "url": "https://example.com/article",
        "analyst": "barrett",
        "trust_tier": "core",
        "title": "Test Article",
        "published_at": "2025-03-15",
        "content_tag": "",
        "cookies": "",
    }
    defaults.update(overrides)
    return ArticleEntry(**defaults)


def test_dry_run_includes_articles(
    batch_settings,
    batch_kb_conn,
    batch_chroma,
    mock_openai_client,
):
    config = _make_config(articles=[_make_article()])
    results = run_batch(
        config=config,
        domain_filter=None,
        settings=batch_settings,
        kb_conn=batch_kb_conn,
        chroma_client=batch_chroma,
        openai_client=mock_openai_client,
        dry_run=True,
    )
    assert len(results) == 1
    assert results[0].status == "dry_run"
    assert results[0].url_or_path == "https://example.com/article"
    assert results[0].channel_name is None


@patch("knowledge_base.batch.ingest_web")
def test_run_batch_processes_articles(
    mock_ingest,
    batch_settings,
    batch_kb_conn,
    batch_chroma,
    mock_openai_client,
):
    mock_ingest.return_value = "content-id-a1"
    batch_kb_conn.execute(
        "INSERT INTO vector_sync VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("content-id-a1", "fantasy_football", 4, "test", 500, "2026-01-01", "success"),
    )
    batch_kb_conn.commit()

    config = _make_config(articles=[_make_article()])
    results = run_batch(
        config=config,
        domain_filter=None,
        settings=batch_settings,
        kb_conn=batch_kb_conn,
        chroma_client=batch_chroma,
        openai_client=mock_openai_client,
    )
    assert len(results) == 1
    assert results[0].status == "ingested"
    assert results[0].chunks == 4
    mock_ingest.assert_called_once()
    call_kwargs = mock_ingest.call_args.kwargs
    assert call_kwargs["url"] == "https://example.com/article"
    assert call_kwargs["analyst"] == "barrett"
    assert call_kwargs["title_override"] == "Test Article"
    assert call_kwargs["season"] == 2025  # inherited from the domain


@patch("knowledge_base.batch.ingest_web")
def test_article_season_overrides_domain(
    mock_ingest,
    batch_settings,
    batch_kb_conn,
    batch_chroma,
    mock_openai_client,
):
    """Per-entry season lets one domain hold several seasons of curated work —
    the whole point of collapsing the per-season article domains into one collection."""
    mock_ingest.return_value = "content-id-a2"
    config = _make_config(articles=[_make_article(season=2026)])
    run_batch(
        config=config,
        domain_filter=None,
        settings=batch_settings,
        kb_conn=batch_kb_conn,
        chroma_client=batch_chroma,
        openai_client=mock_openai_client,
    )
    assert mock_ingest.call_args.kwargs["season"] == 2026


@patch("knowledge_base.batch.ingest_file")
def test_file_season_overrides_domain(
    mock_ingest,
    batch_settings,
    batch_kb_conn,
    batch_chroma,
    mock_openai_client,
):
    mock_ingest.return_value = "content-id-f2"
    config = _make_config(files=[_make_file(season=2024)])
    run_batch(
        config=config,
        domain_filter=None,
        settings=batch_settings,
        kb_conn=batch_kb_conn,
        chroma_client=batch_chroma,
        openai_client=mock_openai_client,
    )
    assert mock_ingest.call_args.kwargs["season"] == 2024


@patch("knowledge_base.batch.ingest_web")
def test_run_batch_article_failure_continues(
    mock_ingest,
    batch_settings,
    batch_kb_conn,
    batch_chroma,
    mock_openai_client,
):
    mock_ingest.side_effect = RuntimeError("extraction failed")

    config = _make_config(articles=[_make_article()])
    results = run_batch(
        config=config,
        domain_filter=None,
        settings=batch_settings,
        kb_conn=batch_kb_conn,
        chroma_client=batch_chroma,
        openai_client=mock_openai_client,
    )
    assert len(results) == 1
    assert results[0].status == "failed"
    assert results[0].error is not None and "extraction failed" in results[0].error
