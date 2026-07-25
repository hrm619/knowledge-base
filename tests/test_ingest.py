from unittest.mock import patch

import pytest

import chromadb

from knowledge_base.config import Settings
from knowledge_base.db import get_kb_connection, migrate_kb
from knowledge_base.ingest import (
    _compute_hash,
    _check_duplicate,
    ingest_url,
    ingest_file,
    ingest_web,
)
from knowledge_base.web import WebContent


@pytest.fixture
def ingest_settings():
    return Settings(
        openai_api_key="test-key",
        kb_db_path=":memory:",
        chroma_persist_dir="",
        chunk_size=500,
        chunk_overlap=50,
        chunk_tolerance=50,
    )


@pytest.fixture
def ingest_kb_conn():
    conn = get_kb_connection(":memory:")
    migrate_kb(conn)
    return conn


@pytest.fixture
def ingest_chroma():
    """Isolated chroma client for ingest tests (avoids dimension conflicts)."""
    return chromadb.Client()


def test_compute_hash_deterministic():
    assert _compute_hash("hello") == _compute_hash("hello")
    assert _compute_hash("hello") != _compute_hash("world")
    assert len(_compute_hash("test")) == 64


def test_check_duplicate_no_match(ingest_kb_conn, ingest_chroma):
    collection = ingest_chroma.get_or_create_collection("dup_test")
    result = _check_duplicate(ingest_kb_conn, "nonexistent_hash", False, collection)
    assert result is None


@patch("knowledge_base.ingest._extract_youtube_metadata")
@patch("yt_transcriber.pipeline.process_url_to_transcript")
@patch("knowledge_base.ingest.embed_chunks")
def test_ingest_url_full_flow(
    mock_embed,
    mock_transcript,
    mock_meta,
    ingest_kb_conn,
    ingest_settings,
    ingest_chroma,
    mock_openai_client,
):
    mock_meta.return_value = {
        "title": "Test Video",
        "published_at": "2025-08-14",
        "uploader": "TestChannel",
    }
    mock_transcript.return_value = "This is a test transcript about fantasy football analysis and strategy."
    mock_embed.return_value = [[0.1] * 1536]

    content_id = ingest_url(
        url="https://youtube.com/watch?v=abc123",
        analyst="winks",
        trust_tier="core",
        domain="fantasy_football",
        season=2025,
        content_tag="preview",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
    )

    assert content_id
    row = ingest_kb_conn.execute("SELECT * FROM content_record WHERE content_id = ?", (content_id,)).fetchone()
    assert row is not None
    assert dict(row)["analyst"] == "winks"
    assert dict(row)["content_tag"] == "preview"
    assert dict(row)["domain"] == "fantasy_football"

    # vector_sync should also be recorded
    sync = ingest_kb_conn.execute("SELECT * FROM vector_sync WHERE content_id = ?", (content_id,)).fetchone()
    assert sync is not None


@patch("knowledge_base.ingest._extract_youtube_metadata")
@patch("yt_transcriber.pipeline.process_url_to_transcript")
@patch("knowledge_base.ingest.embed_chunks")
def test_ingest_url_derives_season_from_upload_date(
    mock_embed,
    mock_transcript,
    mock_meta,
    ingest_kb_conn,
    ingest_settings,
    ingest_chroma,
    mock_openai_client,
):
    """season=None derives from the upload date, and reaches both stores."""
    mock_meta.return_value = {
        "title": "July 2026 Video",
        "published_at": "2026-07-25",
        "uploader": "TestChannel",
    }
    mock_transcript.return_value = "Fantasy football content published during the 2026 preseason."
    mock_embed.return_value = [[0.1] * 1536]

    content_id = ingest_url(
        url="https://youtube.com/watch?v=derive",
        analyst="jj",
        trust_tier="core",
        domain="fantasy_football",
        season=None,
        content_tag="preview",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
    )

    row = ingest_kb_conn.execute("SELECT season FROM content_record WHERE content_id = ?", (content_id,)).fetchone()
    assert dict(row)["season"] == 2026

    # The chunk metadata is what `kb search --season` filters on, so it must agree
    # with kb.db or the two stores disagree about the same content.
    collection = ingest_chroma.get_collection("fantasy_football")
    chunks = collection.get(where={"content_id": content_id}, include=["metadatas"])
    assert chunks["metadatas"]
    assert all(m["season"] == 2026 for m in chunks["metadatas"])


@patch("knowledge_base.ingest._extract_youtube_metadata")
@patch("yt_transcriber.pipeline.process_url_to_transcript")
@patch("knowledge_base.ingest.embed_chunks")
def test_ingest_url_explicit_season_overrides_derivation(
    mock_embed,
    mock_transcript,
    mock_meta,
    ingest_kb_conn,
    ingest_settings,
    ingest_chroma,
    mock_openai_client,
):
    """A declared season still wins — retrospectives can discuss an older season."""
    mock_meta.return_value = {"title": "Retro", "published_at": "2026-07-25", "uploader": "T"}
    mock_transcript.return_value = "A look back at how the 2024 season actually played out."
    mock_embed.return_value = [[0.1] * 1536]

    content_id = ingest_url(
        url="https://youtube.com/watch?v=retro",
        analyst="jj",
        trust_tier="core",
        domain="fantasy_football",
        season=2024,
        content_tag="retrospective",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
    )

    row = ingest_kb_conn.execute("SELECT season FROM content_record WHERE content_id = ?", (content_id,)).fetchone()
    assert dict(row)["season"] == 2024


@patch("knowledge_base.ingest._extract_youtube_metadata")
@patch("yt_transcriber.pipeline.process_url_to_transcript")
@patch("knowledge_base.ingest.embed_chunks")
def test_ingest_url_dedup_skips(
    mock_embed,
    mock_transcript,
    mock_meta,
    ingest_kb_conn,
    ingest_settings,
    ingest_chroma,
    mock_openai_client,
):
    mock_meta.return_value = {"title": "T", "published_at": "", "uploader": ""}
    mock_transcript.return_value = "Duplicate content text for dedup testing."
    mock_embed.return_value = [[0.1] * 1536]

    id1 = ingest_url(
        url="https://youtube.com/watch?v=x",
        analyst="a",
        trust_tier="core",
        domain="ingest_test",
        season=0,
        content_tag="",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
    )
    id2 = ingest_url(
        url="https://youtube.com/watch?v=y",
        analyst="a",
        trust_tier="core",
        domain="ingest_test",
        season=0,
        content_tag="",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
    )
    assert id1 == id2
    # embed_chunks should only be called once
    assert mock_embed.call_count == 1


@patch("knowledge_base.ingest._extract_youtube_metadata")
@patch("yt_transcriber.pipeline.process_url_to_transcript")
@patch("knowledge_base.ingest.embed_chunks")
def test_ingest_url_force_re_ingests(
    mock_embed,
    mock_transcript,
    mock_meta,
    ingest_kb_conn,
    ingest_settings,
    ingest_chroma,
    mock_openai_client,
):
    mock_meta.return_value = {"title": "T", "published_at": "", "uploader": ""}
    mock_transcript.return_value = "Content to re-ingest with force."
    mock_embed.return_value = [[0.1] * 1536]

    id1 = ingest_url(
        url="https://youtube.com/watch?v=x",
        analyst="a",
        trust_tier="core",
        domain="ingest_test",
        season=0,
        content_tag="",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
    )
    id2 = ingest_url(
        url="https://youtube.com/watch?v=x",
        analyst="a",
        trust_tier="core",
        domain="ingest_test",
        season=0,
        content_tag="",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
        force=True,
    )
    assert id1 != id2  # New content_id after force
    assert mock_embed.call_count == 2


@patch("knowledge_base.ingest.embed_chunks")
def test_ingest_file_txt(
    mock_embed,
    ingest_kb_conn,
    ingest_settings,
    ingest_chroma,
    mock_openai_client,
    tmp_path,
):
    f = tmp_path / "article.txt"
    f.write_text("This is a test article about RB aging curves and fantasy football.")
    mock_embed.return_value = [[0.1] * 1536]

    content_id = ingest_file(
        file_path=f,
        analyst="barrett",
        trust_tier="core",
        domain="fantasy_football",
        title="RB Aging Curves",
        season=2025,
        content_tag="evergreen",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
    )

    assert content_id
    row = ingest_kb_conn.execute("SELECT * FROM content_record WHERE content_id = ?", (content_id,)).fetchone()
    assert dict(row)["analyst"] == "barrett"
    assert dict(row)["source_type"] == "article"  # .txt -> article


@patch("knowledge_base.ingest.embed_chunks")
def test_ingest_file_dedup(
    mock_embed,
    ingest_kb_conn,
    ingest_settings,
    ingest_chroma,
    mock_openai_client,
    tmp_path,
):
    f = tmp_path / "article.txt"
    f.write_text("Same content for dedup test in file ingestion.")
    mock_embed.return_value = [[0.1] * 1536]

    id1 = ingest_file(
        file_path=f,
        analyst="a",
        trust_tier="core",
        domain="ingest_test",
        title="T",
        season=0,
        content_tag="",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
    )
    id2 = ingest_file(
        file_path=f,
        analyst="a",
        trust_tier="core",
        domain="ingest_test",
        title="T",
        season=0,
        content_tag="",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
    )
    assert id1 == id2
    assert mock_embed.call_count == 1


# --- Web ingestion tests ---

SAMPLE_WEB_TEXT = (
    "This is a test web article about fantasy football analysis and strategy. "
    "It covers running back aging curves, offensive coordinator changes, and "
    "target share volatility in year-over-year production."
)


@patch("knowledge_base.web.fetch_and_extract")
@patch("knowledge_base.ingest.embed_chunks")
def test_ingest_web_full_flow(
    mock_embed,
    mock_fetch,
    ingest_kb_conn,
    ingest_settings,
    ingest_chroma,
    mock_openai_client,
):
    mock_fetch.return_value = WebContent(
        text=SAMPLE_WEB_TEXT,
        title="RB Aging Curves",
        author="Scott Barrett",
        published_at="2025-03-15",
    )
    mock_embed.return_value = [[0.1] * 1536]

    content_id = ingest_web(
        url="https://example.com/article",
        analyst="barrett",
        trust_tier="core",
        domain="fantasy_football",
        season=2025,
        content_tag="evergreen",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
    )

    assert content_id
    row = ingest_kb_conn.execute("SELECT * FROM content_record WHERE content_id = ?", (content_id,)).fetchone()
    assert row is not None
    record = dict(row)
    assert record["analyst"] == "barrett"
    assert record["source_type"] == "web"
    assert record["url"] == "https://example.com/article"
    assert record["title"] == "RB Aging Curves"
    assert record["published_at"] == "2025-03-15"

    sync = ingest_kb_conn.execute("SELECT * FROM vector_sync WHERE content_id = ?", (content_id,)).fetchone()
    assert sync is not None


@patch("knowledge_base.web.fetch_and_extract")
@patch("knowledge_base.ingest.embed_chunks")
def test_ingest_web_dedup_skips(
    mock_embed,
    mock_fetch,
    ingest_kb_conn,
    ingest_settings,
    ingest_chroma,
    mock_openai_client,
):
    mock_fetch.return_value = WebContent(
        text=SAMPLE_WEB_TEXT,
        title="T",
        author="",
        published_at="",
    )
    mock_embed.return_value = [[0.1] * 1536]

    id1 = ingest_web(
        url="https://example.com/a",
        analyst="a",
        trust_tier="core",
        domain="ingest_test",
        season=0,
        content_tag="",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
    )
    id2 = ingest_web(
        url="https://example.com/b",
        analyst="a",
        trust_tier="core",
        domain="ingest_test",
        season=0,
        content_tag="",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
    )
    assert id1 == id2
    assert mock_embed.call_count == 1


@patch("knowledge_base.web.fetch_and_extract")
@patch("knowledge_base.ingest.embed_chunks")
def test_ingest_web_force_re_ingests(
    mock_embed,
    mock_fetch,
    ingest_kb_conn,
    ingest_settings,
    ingest_chroma,
    mock_openai_client,
):
    mock_fetch.return_value = WebContent(
        text=SAMPLE_WEB_TEXT,
        title="T",
        author="",
        published_at="",
    )
    mock_embed.return_value = [[0.1] * 1536]

    id1 = ingest_web(
        url="https://example.com/a",
        analyst="a",
        trust_tier="core",
        domain="ingest_test",
        season=0,
        content_tag="",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
    )
    id2 = ingest_web(
        url="https://example.com/a",
        analyst="a",
        trust_tier="core",
        domain="ingest_test",
        season=0,
        content_tag="",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
        force=True,
    )
    assert id1 != id2
    assert mock_embed.call_count == 2


@patch("knowledge_base.web.fetch_and_extract")
@patch("knowledge_base.ingest.embed_chunks")
def test_ingest_web_title_override(
    mock_embed,
    mock_fetch,
    ingest_kb_conn,
    ingest_settings,
    ingest_chroma,
    mock_openai_client,
):
    mock_fetch.return_value = WebContent(
        text=SAMPLE_WEB_TEXT,
        title="Auto Title",
        author="",
        published_at="",
    )
    mock_embed.return_value = [[0.1] * 1536]

    content_id = ingest_web(
        url="https://example.com/a",
        analyst="a",
        trust_tier="core",
        domain="ingest_test",
        season=0,
        content_tag="",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
        title_override="Manual Title",
    )

    row = ingest_kb_conn.execute("SELECT title FROM content_record WHERE content_id = ?", (content_id,)).fetchone()
    assert dict(row)["title"] == "Manual Title"


@patch("knowledge_base.web.fetch_and_extract")
@patch("knowledge_base.ingest.embed_chunks")
def test_ingest_web_falls_back_to_url_as_title(
    mock_embed,
    mock_fetch,
    ingest_kb_conn,
    ingest_settings,
    ingest_chroma,
    mock_openai_client,
):
    mock_fetch.return_value = WebContent(
        text=SAMPLE_WEB_TEXT,
        title="",
        author="",
        published_at="",
    )
    mock_embed.return_value = [[0.1] * 1536]

    content_id = ingest_web(
        url="https://example.com/no-title",
        analyst="a",
        trust_tier="core",
        domain="ingest_test",
        season=0,
        content_tag="",
        settings=ingest_settings,
        kb_conn=ingest_kb_conn,
        chroma_client=ingest_chroma,
        openai_client=mock_openai_client,
    )

    row = ingest_kb_conn.execute("SELECT title FROM content_record WHERE content_id = ?", (content_id,)).fetchone()
    assert dict(row)["title"] == "https://example.com/no-title"
