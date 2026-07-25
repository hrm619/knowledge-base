"""Batch ingestion orchestrator."""

import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import chromadb
import openai

from knowledge_base.config import Settings
from knowledge_base.ingest import ingest_file, ingest_url, ingest_web
from knowledge_base.sources import ChannelEntry, SourcesConfig

logger = logging.getLogger(__name__)


@dataclass
class BatchResult:
    domain: str
    channel_name: str | None
    url_or_path: str
    content_id: str | None
    status: str  # "ingested" | "skipped" | "failed"
    chunks: int = 0
    error: str | None = None


def fetch_channel_urls(channel: ChannelEntry) -> list[str]:
    """Fetch video URLs from a YouTube channel since its cutoff date."""
    from yt_transcriber.channels import fetch_recent_videos

    cutoff_dt = datetime.strptime(channel.cutoff, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return fetch_recent_videos(channel.url, cutoff_dt)


def _resolve_content_tag(entry_tag: str, domain_default: str) -> str:
    return entry_tag if entry_tag else domain_default


def _resolve_season(entry_season: int, domain_default: int) -> int:
    """Per-entry season wins, so one domain can hold several seasons of curated work."""
    return entry_season if entry_season else domain_default


def run_batch(
    config: SourcesConfig,
    domain_filter: str | None,
    settings: Settings,
    kb_conn: sqlite3.Connection,
    chroma_client: chromadb.ClientAPI | None,
    openai_client: openai.OpenAI | None,
    dry_run: bool = False,
    config_dir: Path | None = None,
) -> list[BatchResult]:
    results: list[BatchResult] = []

    for domain_name, domain_cfg in config.domains.items():
        if domain_filter and domain_name != domain_filter:
            continue

        season = domain_cfg.season
        default_tag = domain_cfg.default_content_tag

        # --- Channels ---
        for channel in domain_cfg.channels:
            content_tag = _resolve_content_tag(channel.content_tag, default_tag)

            if dry_run:
                results.append(
                    BatchResult(
                        domain=domain_name,
                        channel_name=channel.name,
                        url_or_path=f"{channel.url} (since {channel.cutoff})",
                        content_id=None,
                        status="dry_run",
                    )
                )
                continue

            # Past the dry_run guard, real ingestion runs: clients are required.
            assert chroma_client is not None and openai_client is not None

            try:
                urls = fetch_channel_urls(channel)
            except Exception as e:
                logger.error("Failed to fetch %s: %s", channel.name, e)
                results.append(
                    BatchResult(
                        domain=domain_name,
                        channel_name=channel.name,
                        url_or_path=channel.url,
                        content_id=None,
                        status="failed",
                        error=f"Channel fetch: {e}",
                    )
                )
                continue

            for url in urls:
                try:
                    content_id = ingest_url(
                        url=url,
                        analyst=channel.analyst,
                        trust_tier=channel.trust_tier,
                        domain=domain_name,
                        # Derived per video from its upload date, never `domain_cfg.season`:
                        # a channel publishes across season boundaries, so one declared
                        # season would mislabel everything outside it.
                        season=None,
                        content_tag=content_tag,
                        settings=settings,
                        kb_conn=kb_conn,
                        chroma_client=chroma_client,
                        openai_client=openai_client,
                    )
                    # Check if it was a dedup skip (content_id returned but no new sync)
                    sync_row = kb_conn.execute(
                        "SELECT chunk_count FROM vector_sync WHERE content_id = ?",
                        (content_id,),
                    ).fetchone()
                    chunk_count = dict(sync_row)["chunk_count"] if sync_row else 0

                    results.append(
                        BatchResult(
                            domain=domain_name,
                            channel_name=channel.name,
                            url_or_path=url,
                            content_id=content_id,
                            status="ingested",
                            chunks=chunk_count,
                        )
                    )
                except Exception as e:
                    logger.error("Failed to ingest %s: %s", url, e)
                    results.append(
                        BatchResult(
                            domain=domain_name,
                            channel_name=channel.name,
                            url_or_path=url,
                            content_id=None,
                            status="failed",
                            error=str(e),
                        )
                    )

        # --- Files ---
        for file_entry in domain_cfg.files:
            content_tag = _resolve_content_tag(file_entry.content_tag, default_tag)
            entry_season = _resolve_season(file_entry.season, season)

            # Resolve path relative to config directory
            if config_dir:
                file_path = config_dir / file_entry.path
            else:
                file_path = Path(file_entry.path)

            if dry_run:
                results.append(
                    BatchResult(
                        domain=domain_name,
                        channel_name=None,
                        url_or_path=str(file_path),
                        content_id=None,
                        status="dry_run",
                    )
                )
                continue

            # Past the dry_run guard, real ingestion runs: clients are required.
            assert chroma_client is not None and openai_client is not None

            try:
                content_id = ingest_file(
                    file_path=file_path,
                    analyst=file_entry.analyst,
                    trust_tier=file_entry.trust_tier,
                    domain=domain_name,
                    title=file_entry.title,
                    season=entry_season,
                    content_tag=content_tag,
                    settings=settings,
                    kb_conn=kb_conn,
                    chroma_client=chroma_client,
                    openai_client=openai_client,
                    published_at=file_entry.published_at,
                )
                sync_row = kb_conn.execute(
                    "SELECT chunk_count FROM vector_sync WHERE content_id = ?",
                    (content_id,),
                ).fetchone()
                chunk_count = dict(sync_row)["chunk_count"] if sync_row else 0

                results.append(
                    BatchResult(
                        domain=domain_name,
                        channel_name=None,
                        url_or_path=str(file_path),
                        content_id=content_id,
                        status="ingested",
                        chunks=chunk_count,
                    )
                )
            except Exception as e:
                logger.error("Failed to ingest %s: %s", file_entry.path, e)
                results.append(
                    BatchResult(
                        domain=domain_name,
                        channel_name=None,
                        url_or_path=str(file_path),
                        content_id=None,
                        status="failed",
                        error=str(e),
                    )
                )

        # --- Articles ---
        for article in domain_cfg.articles:
            content_tag = _resolve_content_tag(article.content_tag, default_tag)
            entry_season = _resolve_season(article.season, season)

            if dry_run:
                results.append(
                    BatchResult(
                        domain=domain_name,
                        channel_name=None,
                        url_or_path=article.url,
                        content_id=None,
                        status="dry_run",
                    )
                )
                continue

            # Past the dry_run guard, real ingestion runs: clients are required.
            assert chroma_client is not None and openai_client is not None

            cookies_path = None
            if article.cookies:
                if config_dir:
                    cookies_path = str(config_dir / article.cookies)
                else:
                    cookies_path = article.cookies

            try:
                content_id = ingest_web(
                    url=article.url,
                    analyst=article.analyst,
                    trust_tier=article.trust_tier,
                    domain=domain_name,
                    season=entry_season,
                    content_tag=content_tag,
                    settings=settings,
                    kb_conn=kb_conn,
                    chroma_client=chroma_client,
                    openai_client=openai_client,
                    title_override=article.title or None,
                    published_at_override=article.published_at or None,
                    cookies_path=cookies_path,
                )
                sync_row = kb_conn.execute(
                    "SELECT chunk_count FROM vector_sync WHERE content_id = ?",
                    (content_id,),
                ).fetchone()
                chunk_count = dict(sync_row)["chunk_count"] if sync_row else 0

                results.append(
                    BatchResult(
                        domain=domain_name,
                        channel_name=None,
                        url_or_path=article.url,
                        content_id=content_id,
                        status="ingested",
                        chunks=chunk_count,
                    )
                )
            except Exception as e:
                logger.error("Failed to ingest %s: %s", article.url, e)
                results.append(
                    BatchResult(
                        domain=domain_name,
                        channel_name=None,
                        url_or_path=article.url,
                        content_id=None,
                        status="failed",
                        error=str(e),
                    )
                )

    return results
