import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import click

from knowledge_base.config import Settings, get_settings, setup_logging
from knowledge_base.db import (
    fetch_content_items,
    fetch_unsynced_content,
    get_kb_connection,
    get_ra_connection,
    list_synced,
    mark_synced,
    migrate_kb,
)

logger = logging.getLogger(__name__)


@dataclass
class AppContext:
    settings: Settings
    kb_conn: sqlite3.Connection


pass_app = click.make_pass_decorator(AppContext)


@click.group()
@click.pass_context
def cli(ctx: click.Context) -> None:
    """Knowledge Base — vector store for quant-edge content."""
    settings = get_settings()
    setup_logging(settings)
    kb_conn = get_kb_connection(settings.kb_db_path)
    migrate_kb(kb_conn)
    ctx.obj = AppContext(settings=settings, kb_conn=kb_conn)


@cli.command()
@click.option("--domain", default=None, help="Only backfill this domain (by name)")
@click.option("--dry-run", is_flag=True, help="Show what would be processed")
@click.option("--force", is_flag=True, help="Re-process already-synced items")
@pass_app
def backfill(app: AppContext, domain: str | None, dry_run: bool, force: bool) -> None:
    """Backfill content from research-assistant into ChromaDB."""
    from knowledge_base.chunker import chunk_text
    from knowledge_base.embedder import (
        delete_chunks_for_content,
        embed_chunks,
        get_chroma_client,
        get_or_create_collection,
        get_openai_client,
        store_chunks,
    )

    ra_conn = get_ra_connection(app.settings.ra_db_path)

    if force:
        content = fetch_content_items(ra_conn, domain)
    else:
        content = fetch_unsynced_content(ra_conn, app.kb_conn, domain)

    if not content:
        click.echo("No content to backfill.")
        return

    click.echo(f"Found {len(content)} content item(s) to process.")

    if dry_run:
        for item in content:
            click.echo(f"  [{item['domain_name']}] {item['title']} ({item['word_count']} words, {item['source_type']})")
        return

    persist_dir = str(Path(app.settings.chroma_persist_dir).expanduser())
    chroma = get_chroma_client(persist_dir)
    openai_client = get_openai_client(app.settings.openai_api_key)

    for item in content:
        title = item["title"]
        domain_name = item["domain_name"]
        click.echo(f"Processing: {title}")

        collection = get_or_create_collection(chroma, domain_name)

        if force:
            delete_chunks_for_content(item["content_id"], collection)

        metadata = {
            "content_id": item["content_id"],
            "source_id": item["source_id"],
            "analyst": item["author"] or "",
            "source_type": item["source_type"] or "",
            "trust_tier": item["trust_tier"] or "",
            "url": item["url"] or "",
            "title": item["title"] or "",
            "published_at": item["published_at"] or "",
            "domain": domain_name,
            "season": 0,
            "positions": "",
        }

        chunks = chunk_text(
            text=item["raw_text"],
            metadata=metadata,
            chunk_size=app.settings.chunk_size,
            chunk_overlap=app.settings.chunk_overlap,
            tolerance=app.settings.chunk_tolerance,
        )

        if not chunks:
            click.echo("  Skipped (no chunks produced)")
            continue

        embeddings = embed_chunks(chunks, openai_client, model=app.settings.embedding_model)
        store_chunks(chunks, embeddings, collection)

        mark_synced(
            app.kb_conn,
            content_id=item["content_id"],
            domain=domain_name,
            chunk_count=len(chunks),
            embedding_model=app.settings.embedding_model,
            chunk_size=app.settings.chunk_size,
        )

        click.echo(f"  Embedded {len(chunks)} chunks into '{domain_name}' collection")

    click.echo("Backfill complete.")


@cli.group()
def ingest() -> None:
    """Ingest content directly into the knowledge base."""
    pass


@ingest.command("url")
@click.argument("url")
@click.option("--analyst", required=True, help="Analyst name")
@click.option(
    "--trust-tier",
    required=True,
    type=click.Choice(["core", "supplementary", "exploratory"]),
)
@click.option("--domain", required=True, help="Domain name for collection")
@click.option(
    "--season",
    default=None,
    type=int,
    help="Season year (for YouTube, derived from the upload date when omitted)",
)
@click.option("--content-tag", default="", help="Content tag (preview, evergreen, retrospective, draft_strategy)")
@click.option("--title", default=None, help="Override auto-detected title")
@click.option("--published-at", default=None, help="Override auto-detected date (YYYY-MM-DD)")
@click.option("--force", is_flag=True, help="Re-ingest even if content hash exists")
@click.option(
    "--cookies",
    default=None,
    type=click.Path(exists=True),
    help="Netscape cookies.txt file for authenticated web fetching",
)
@pass_app
def ingest_url_cmd(
    app: AppContext,
    url: str,
    analyst: str,
    trust_tier: str,
    domain: str,
    season: int | None,
    content_tag: str,
    title: str | None,
    published_at: str | None,
    force: bool,
    cookies: str | None,
) -> None:
    """Ingest a YouTube video or web article into the knowledge base.

    YouTube URLs are transcribed via yt-dlp. All other URLs are fetched
    and article content is extracted automatically. For paywalled sites,
    pass --cookies with an exported Netscape cookies.txt file.
    """
    from knowledge_base.embedder import get_chroma_client, get_openai_client
    from knowledge_base.web import is_youtube_url

    persist_dir = str(Path(app.settings.chroma_persist_dir).expanduser())
    chroma = get_chroma_client(persist_dir)
    openai_client = get_openai_client(app.settings.openai_api_key)

    if is_youtube_url(url):
        from knowledge_base.ingest import ingest_url

        content_id = ingest_url(
            url=url,
            analyst=analyst,
            trust_tier=trust_tier,
            domain=domain,
            season=season,
            content_tag=content_tag,
            settings=app.settings,
            kb_conn=app.kb_conn,
            chroma_client=chroma,
            openai_client=openai_client,
            force=force,
            title_override=title,
            published_at_override=published_at,
        )
    else:
        from knowledge_base.ingest import ingest_web

        content_id = ingest_web(
            url=url,
            analyst=analyst,
            trust_tier=trust_tier,
            domain=domain,
            # Web pages often have no reliable date to derive from; 0 means unset.
            season=season or 0,
            content_tag=content_tag,
            settings=app.settings,
            kb_conn=app.kb_conn,
            chroma_client=chroma,
            openai_client=openai_client,
            force=force,
            title_override=title,
            published_at_override=published_at,
            cookies_path=cookies,
        )
    click.echo(f"Ingested successfully. content_id={content_id}")


@ingest.command("file")
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--analyst", required=True, help="Analyst name")
@click.option(
    "--trust-tier",
    required=True,
    type=click.Choice(["core", "supplementary", "exploratory"]),
)
@click.option("--domain", required=True, help="Domain name for collection")
@click.option("--title", required=True, help="Content title")
@click.option("--season", default=0, type=int, help="Season year")
@click.option("--content-tag", default="", help="Content tag (preview, evergreen, retrospective, draft_strategy)")
@click.option("--published-at", default="", help="Publication date (YYYY-MM-DD)")
@click.option("--force", is_flag=True, help="Re-ingest even if content hash exists")
@pass_app
def ingest_file_cmd(
    app: AppContext,
    file_path: str,
    analyst: str,
    trust_tier: str,
    domain: str,
    title: str,
    season: int,
    content_tag: str,
    published_at: str,
    force: bool,
) -> None:
    """Ingest a local file (PDF, HTML, MD, TXT, RTF) into the knowledge base."""
    from knowledge_base.embedder import get_chroma_client, get_openai_client
    from knowledge_base.ingest import ingest_file

    persist_dir = str(Path(app.settings.chroma_persist_dir).expanduser())
    chroma = get_chroma_client(persist_dir)
    openai_client = get_openai_client(app.settings.openai_api_key)

    content_id = ingest_file(
        file_path=Path(file_path),
        analyst=analyst,
        trust_tier=trust_tier,
        domain=domain,
        title=title,
        season=season,
        content_tag=content_tag,
        settings=app.settings,
        kb_conn=app.kb_conn,
        chroma_client=chroma,
        openai_client=openai_client,
        force=force,
        published_at=published_at,
    )
    click.echo(f"Ingested successfully. content_id={content_id}")


@ingest.command("batch")
@click.option(
    "--config",
    "config_path",
    required=True,
    type=click.Path(exists=True),
    help="Path to sources.yaml",
)
@click.option("--domain", default=None, help="Only process this domain")
@click.option("--dry-run", is_flag=True, help="Show what would be processed")
@pass_app
def ingest_batch_cmd(app: AppContext, config_path: str, domain: str | None, dry_run: bool) -> None:
    """Batch ingest from a sources.yaml config file."""
    from knowledge_base.batch import run_batch
    from knowledge_base.embedder import get_chroma_client, get_openai_client
    from knowledge_base.sources import load_sources_config

    config = load_sources_config(Path(config_path))
    click.echo(f"Loaded config: {config_path}")

    if not dry_run and not app.settings.openai_api_key:
        click.echo("Error: OPENAI_API_KEY not set.", err=True)
        raise SystemExit(1)

    persist_dir = str(Path(app.settings.chroma_persist_dir).expanduser())

    if dry_run:
        chroma = None
        openai_client = None
    else:
        chroma = get_chroma_client(persist_dir)
        openai_client = get_openai_client(app.settings.openai_api_key)

    results = run_batch(
        config=config,
        domain_filter=domain,
        settings=app.settings,
        kb_conn=app.kb_conn,
        chroma_client=chroma,
        openai_client=openai_client,
        dry_run=dry_run,
        config_dir=Path(config_path).parent,
    )

    # Print results
    if dry_run:
        click.echo("\nDry run — would process:")
        for r in results:
            if r.channel_name:
                source = f"[{r.channel_name}]"
            elif r.url_or_path.startswith(("http://", "https://")):
                source = "[article]"
            else:
                source = "[file]"
            click.echo(f"  {source} {r.url_or_path}")
    else:
        ingested = sum(1 for r in results if r.status == "ingested")
        skipped = sum(1 for r in results if r.status == "skipped")
        failed = sum(1 for r in results if r.status == "failed")
        total_chunks = sum(r.chunks for r in results)

        for r in results:
            if r.status == "failed":
                click.echo(f"  FAILED: {r.url_or_path} — {r.error}")

        click.echo("\nSummary:")
        click.echo(f"  Ingested: {ingested}  Skipped: {skipped}  Failed: {failed}")
        click.echo(f"  Total chunks: {total_chunks}")


@cli.command()
@click.argument("query")
@click.option("--domain", default=None, help="Search within this domain collection")
@click.option("--analyst", default=None, help="Filter by analyst name")
@click.option(
    "--trust-tier",
    default=None,
    type=click.Choice(["core", "supplementary", "exploratory"]),
)
@click.option("--source-type", default=None, help="Filter by source type")
@click.option("--date-from", default=None, help="Published after (YYYY-MM-DD)")
@click.option("--date-to", default=None, help="Published before (YYYY-MM-DD)")
@click.option("--season", default=None, type=int, help="Filter by season")
@click.option("--content-tag", default=None, help="Filter by content tag")
@click.option("--top-k", default=5, type=int, help="Number of results")
@pass_app
def search(
    app: AppContext,
    query: str,
    domain: str | None,
    analyst: str | None,
    trust_tier: str | None,
    source_type: str | None,
    date_from: str | None,
    date_to: str | None,
    season: int | None,
    content_tag: str | None,
    top_k: int,
) -> None:
    """Semantic search across the knowledge base."""
    from knowledge_base.embedder import (
        get_chroma_client,
        get_openai_client,
    )
    from knowledge_base.vector_store import build_where_filter, search as vs_search

    persist_dir = str(Path(app.settings.chroma_persist_dir).expanduser())
    chroma = get_chroma_client(persist_dir)
    openai_client = get_openai_client(app.settings.openai_api_key)

    # Determine which collection(s) to search
    if domain:
        collection_names = [domain]
    else:
        collection_names = [c.name for c in chroma.list_collections()]

    if not collection_names:
        click.echo("No collections found. Run 'kb backfill' or 'kb ingest' first.")
        return

    where = build_where_filter(
        analyst=analyst,
        trust_tier=trust_tier,
        source_type=source_type,
        date_from=date_from,
        date_to=date_to,
        season=season,
        content_tag=content_tag,
    )

    all_results = []
    for name in collection_names:
        collection = chroma.get_collection(name)
        results = vs_search(
            query=query,
            collection=collection,
            client=openai_client,
            model=app.settings.embedding_model,
            top_k=top_k,
            where=where,
        )
        all_results.extend(results)

    # Sort by distance (ascending = most similar first)
    all_results.sort(key=lambda r: r.distance)
    all_results = all_results[:top_k]

    if not all_results:
        click.echo("No results found.")
        return

    for i, r in enumerate(all_results, 1):
        click.echo(f"\n{'=' * 60}")
        click.echo(f"Result {i} (distance: {r.distance:.4f})")
        click.echo(f"Source: {r.metadata.get('analyst', '?')} — {r.metadata.get('title', '?')}")
        click.echo(f"Type: {r.metadata.get('source_type', '?')} | Trust: {r.metadata.get('trust_tier', '?')}")
        click.echo("-" * 60)
        # Show the chunk text without the metadata header
        lines = r.text.split("\n\n", 1)
        body = lines[1] if len(lines) > 1 else r.text
        click.echo(body[:500] + ("..." if len(body) > 500 else ""))


@cli.command()
@click.option("--domain", default=None, help="Show status for this domain only")
@pass_app
def status(app: AppContext, domain: str | None) -> None:
    """Show sync status: total content items vs synced."""
    try:
        ra_conn = get_ra_connection(app.settings.ra_db_path)
        ra_content = fetch_content_items(ra_conn, domain)
        ra_count = len(ra_content)
    except FileNotFoundError:
        click.echo(f"Warning: RA database not found at {app.settings.ra_db_path}")
        ra_count = 0

    synced = list_synced(app.kb_conn, domain)
    synced_count = len(synced)

    click.echo(f"Content items in research-assistant: {ra_count}")
    click.echo(f"Synced to vector store:              {synced_count}")
    click.echo(f"Pending:                             {ra_count - synced_count}")

    if synced:
        # Group by domain
        domains: dict[str, int] = {}
        total_chunks = 0
        for s in synced:
            domains[s["domain"]] = domains.get(s["domain"], 0) + 1
            total_chunks += s["chunk_count"]

        click.echo(f"\nTotal chunks embedded: {total_chunks}")
        click.echo("\nBy domain:")
        for d, count in sorted(domains.items()):
            click.echo(f"  {d}: {count} content item(s)")
