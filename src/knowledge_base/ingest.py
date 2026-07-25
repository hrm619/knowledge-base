"""Ingestion logic for URL and file-based content."""

import hashlib
import logging
import sqlite3
from pathlib import Path
from uuid import uuid4

import chromadb
import openai

from knowledge_base.chunker import chunk_text
from knowledge_base.config import Settings
from knowledge_base.db import (
    delete_content_record,
    get_content_by_hash,
    insert_content_record,
    mark_synced,
)
from knowledge_base.embedder import (
    delete_chunks_for_content,
    embed_chunks,
    get_or_create_collection,
    store_chunks,
)
from knowledge_base.seasons import season_for_date

logger = logging.getLogger(__name__)


def _compute_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_youtube_metadata(url: str) -> dict:
    import yt_dlp

    opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)

    upload_date = info.get("upload_date", "")
    if upload_date and len(upload_date) == 8:
        published_at = f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:8]}"
    else:
        published_at = ""

    return {
        "title": info.get("title", ""),
        "published_at": published_at,
        "uploader": info.get("uploader", ""),
    }


def _check_duplicate(
    kb_conn: sqlite3.Connection,
    raw_text_hash: str,
    force: bool,
    collection: chromadb.Collection,
) -> str | None:
    existing = get_content_by_hash(kb_conn, raw_text_hash)
    if existing is None:
        return None
    if not force:
        return existing["content_id"]
    # Force: delete old data
    old_id = existing["content_id"]
    delete_chunks_for_content(old_id, collection)
    delete_content_record(kb_conn, old_id)
    kb_conn.execute("DELETE FROM vector_sync WHERE content_id = ?", (old_id,))
    kb_conn.commit()
    return None


def _run_pipeline(
    raw_text: str,
    metadata: dict,
    settings: Settings,
    collection: chromadb.Collection,
    openai_client: openai.OpenAI,
) -> int:
    chunks = chunk_text(
        text=raw_text,
        metadata=metadata,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        tolerance=settings.chunk_tolerance,
    )
    if not chunks:
        return 0
    embeddings = embed_chunks(chunks, openai_client, model=settings.embedding_model)
    store_chunks(chunks, embeddings, collection)
    return len(chunks)


def ingest_url(
    url: str,
    analyst: str,
    trust_tier: str,
    domain: str,
    season: int | None,
    content_tag: str,
    settings: Settings,
    kb_conn: sqlite3.Connection,
    chroma_client: chromadb.ClientAPI,
    openai_client: openai.OpenAI,
    force: bool = False,
    title_override: str | None = None,
    published_at_override: str | None = None,
) -> str:
    """Ingest a YouTube video. Pass `season=None` to derive it from the upload date.

    Channel feeds publish across season boundaries, so callers iterating a channel
    should always pass None rather than a single declared season.
    """
    from yt_transcriber.pipeline import process_url_to_transcript

    # Get metadata from YouTube
    yt_meta = _extract_youtube_metadata(url)
    title = title_override or yt_meta["title"]
    published_at = published_at_override or yt_meta["published_at"]
    if season is None:
        season = season_for_date(published_at)

    # Transcribe
    logger.info("Transcribing: %s", title)
    raw_text = process_url_to_transcript(url)
    if not raw_text or not raw_text.strip():
        raise RuntimeError(f"Transcription returned empty text for {url}")

    raw_text_hash = _compute_hash(raw_text)
    collection = get_or_create_collection(chroma_client, domain)

    # Dedup check
    existing_id = _check_duplicate(kb_conn, raw_text_hash, force, collection)
    if existing_id:
        logger.info("Skipping duplicate: %s (content_id=%s)", title, existing_id)
        return existing_id

    content_id = str(uuid4())
    metadata = {
        "content_id": content_id,
        "source_id": "",
        "analyst": analyst,
        "source_type": "youtube",
        "trust_tier": trust_tier,
        "url": url,
        "title": title,
        "published_at": published_at,
        "domain": domain,
        "season": season,
        "positions": "",
        "content_tag": content_tag,
    }

    chunk_count = _run_pipeline(raw_text, metadata, settings, collection, openai_client)
    logger.info("Embedded %d chunks for: %s", chunk_count, title)

    insert_content_record(
        kb_conn,
        content_id=content_id,
        domain=domain,
        title=title,
        analyst=analyst,
        source_type="youtube",
        trust_tier=trust_tier,
        url=url,
        published_at=published_at,
        season=season,
        content_tag=content_tag,
        raw_text_hash=raw_text_hash,
        word_count=len(raw_text.split()),
    )
    mark_synced(
        kb_conn,
        content_id=content_id,
        domain=domain,
        chunk_count=chunk_count,
        embedding_model=settings.embedding_model,
        chunk_size=settings.chunk_size,
    )

    return content_id


def ingest_web(
    url: str,
    analyst: str,
    trust_tier: str,
    domain: str,
    season: int,
    content_tag: str,
    settings: Settings,
    kb_conn: sqlite3.Connection,
    chroma_client: chromadb.ClientAPI,
    openai_client: openai.OpenAI,
    force: bool = False,
    title_override: str | None = None,
    published_at_override: str | None = None,
    cookies_path: str | None = None,
) -> str:
    """Ingest a web article into the knowledge base."""
    from knowledge_base.web import fetch_and_extract

    web_content = fetch_and_extract(url, cookies_path=cookies_path)
    title = title_override or web_content.title or url
    published_at = published_at_override or web_content.published_at
    raw_text = web_content.text

    raw_text_hash = _compute_hash(raw_text)
    collection = get_or_create_collection(chroma_client, domain)

    existing_id = _check_duplicate(kb_conn, raw_text_hash, force, collection)
    if existing_id:
        logger.info("Skipping duplicate: %s (content_id=%s)", title, existing_id)
        return existing_id

    content_id = str(uuid4())
    metadata = {
        "content_id": content_id,
        "source_id": "",
        "analyst": analyst,
        "source_type": "web",
        "trust_tier": trust_tier,
        "url": url,
        "title": title,
        "published_at": published_at,
        "domain": domain,
        "season": season,
        "positions": "",
        "content_tag": content_tag,
    }

    chunk_count = _run_pipeline(raw_text, metadata, settings, collection, openai_client)
    logger.info("Embedded %d chunks for: %s", chunk_count, title)

    insert_content_record(
        kb_conn,
        content_id=content_id,
        domain=domain,
        title=title,
        analyst=analyst,
        source_type="web",
        trust_tier=trust_tier,
        url=url,
        published_at=published_at,
        season=season,
        content_tag=content_tag,
        raw_text_hash=raw_text_hash,
        word_count=len(raw_text.split()),
    )
    mark_synced(
        kb_conn,
        content_id=content_id,
        domain=domain,
        chunk_count=chunk_count,
        embedding_model=settings.embedding_model,
        chunk_size=settings.chunk_size,
    )

    return content_id


def ingest_file(
    file_path: Path,
    analyst: str,
    trust_tier: str,
    domain: str,
    title: str,
    season: int,
    content_tag: str,
    settings: Settings,
    kb_conn: sqlite3.Connection,
    chroma_client: chromadb.ClientAPI,
    openai_client: openai.OpenAI,
    force: bool = False,
    published_at: str = "",
) -> str:
    from knowledge_base.parsers import extract_text

    raw_text = extract_text(file_path)
    if not raw_text or not raw_text.strip():
        raise RuntimeError(f"No text extracted from {file_path}")

    raw_text_hash = _compute_hash(raw_text)
    collection = get_or_create_collection(chroma_client, domain)

    existing_id = _check_duplicate(kb_conn, raw_text_hash, force, collection)
    if existing_id:
        logger.info("Skipping duplicate: %s (content_id=%s)", title, existing_id)
        return existing_id

    # Determine source_type from file extension
    ext = file_path.suffix.lower().lstrip(".")
    source_type = ext if ext in ("pdf", "html", "rtf") else "article"

    content_id = str(uuid4())
    metadata = {
        "content_id": content_id,
        "source_id": "",
        "analyst": analyst,
        "source_type": source_type,
        "trust_tier": trust_tier,
        "url": "",
        "title": title,
        "published_at": published_at,
        "domain": domain,
        "season": season,
        "positions": "",
        "content_tag": content_tag,
    }

    chunk_count = _run_pipeline(raw_text, metadata, settings, collection, openai_client)
    logger.info("Embedded %d chunks for: %s", chunk_count, title)

    insert_content_record(
        kb_conn,
        content_id=content_id,
        domain=domain,
        title=title,
        analyst=analyst,
        source_type=source_type,
        trust_tier=trust_tier,
        url="",
        published_at=published_at,
        season=season,
        content_tag=content_tag,
        raw_text_hash=raw_text_hash,
        word_count=len(raw_text.split()),
    )
    mark_synced(
        kb_conn,
        content_id=content_id,
        domain=domain,
        chunk_count=chunk_count,
        embedding_model=settings.embedding_model,
        chunk_size=settings.chunk_size,
    )

    return content_id
