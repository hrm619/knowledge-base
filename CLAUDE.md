# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**knowledge-base** is the vector store and semantic search layer for the quant-edge platform. It reads content from `research-assistant`'s SQLite database, chunks it into passages, embeds via OpenAI, and stores in ChromaDB for semantic retrieval. It does NOT modify research-assistant's schema — sync tracking lives in its own `kb.db`.

## Development Setup

Uses **uv** for package management. Python 3.13.

```bash
uv sync                # install dependencies
uv run kb --help       # CLI entry point
```

Requires `OPENAI_API_KEY` in `.env` (gitignored) for embedding. Config in `src/knowledge_base/config.py`. Defaults:
- `ra_db_path`: `~/.research-assistant/ra.db`
- `kb_db_path`: `~/.knowledge-base/kb.db`
- `chroma_persist_dir`: `~/.knowledge-base/chroma`

## Testing

```bash
uv run pytest                        # run all tests
uv run pytest tests/test_foo.py      # single file
uv run pytest -k "test_name"         # single test by name
```

All OpenAI calls are mocked. ChromaDB uses in-memory client. No API keys needed for tests.

Tests marked `integration` need local-only captures that live outside the repo (see `files_from:`
below) and skip with an explanatory reason when those are absent — that is why CI is green on a
fresh checkout without the test being a no-op here. `uv run pytest -m integration` selects them.

## Lint, Format, Type-check (gated in CI)

Astral tooling, installed via the `dev` extra (`uv pip install -e ".[dev]"`):

```bash
uv run ruff check src/ tests/          # lint
uv run ruff format --check src/ tests/ # format check (drop `--check` to apply)
uv run ty check src/ tests/            # type check
uv run pytest                          # tests
```

`.github/workflows/ci.yml` runs all four on push to `main` and on PRs. Ruff (lint + format) and ty each gate **both** prod (`src/`) and tests (`tests/`) as separate steps; pytest exercises prod code through the suite. Any failure blocks the merge. Ruff config (`select = E4,E7,E9,F`, line-length 120) and ty live in `pyproject.toml`. Keep all four green when adding code.

## CLI Commands

```bash
kb backfill [--domain NAME] [--dry-run] [--force]   # Sync RA content to ChromaDB
kb search "query" [--domain NAME] [--analyst NAME]   # Semantic search
kb status [--domain NAME]                             # Show sync status
kb ingest url <URL> --analyst NAME --trust-tier TIER --domain NAME  # YouTube or web article
kb ingest file <PATH> --analyst NAME --trust-tier TIER --domain NAME --title TITLE  # Local file
kb ingest batch --config sources.yaml [--domain NAME] [--dry-run]   # Batch ingest from YAML
```

The `ingest url` command auto-detects YouTube vs web URLs. For paywalled web articles, pass `--cookies path/to/cookies.txt` (Netscape format). Batch config supports `channels`, `files`, and `articles` lists per domain.

## Architecture

- **Package layout**: `src/knowledge_base/` (src layout, hatchling build)
- **Entry point**: `kb` -> `knowledge_base.cli:cli` (Click)
- **Own DB**: `kb.db` with `vector_sync` table tracking which content_items are embedded
- **RA DB**: Read-only sqlite3 connection to `ra.db` — no imports from research-assistant
- **Vector store**: ChromaDB with persistent storage, one collection per domain
- **Backups**: `scripts/backup_corpus.sh [dest_dir]` (default `~/.knowledge-base-backups`, a
  sibling of the data dir so a backup never archives its own predecessors) tars `~/.knowledge-base/`
  whole. No retention policy; prune old snapshots by hand — the corpus is ~1GB, so tarballs aren't
  small.
- **Embeddings**: OpenAI `text-embedding-3-small`, 1536 dimensions
- **Chunking**: 500 tokens, 50 overlap, sentence-boundary snapping, metadata headers prepended
- **`season` is derived for channels, declared for files/articles**: `seasons.season_for_date`
  maps a publication date to an NFL season (March boundary — post-Super-Bowl content is about the
  upcoming season). `batch.py` passes `season=None` for channel videos so each gets its own; a
  domain-level `season:` in the config would be a constant where a variable is needed, and it was
  stamping every video in `fantasy_football` as 2025 from Dec 2024 through Jul 2026 (488 of 1,413
  rows wrong; backfilled 2026-07-25). Curated `files`/`articles` keep the declared value. Passing
  an explicit season to `ingest_url` still overrides derivation (e.g. a retrospective).
- **`season` lives in two stores and must agree**: `content_record.season` in kb.db *and* every
  chunk's chroma metadata, which is what `kb search --season` filters on. Updating one alone leaves
  them disagreeing. It is *not* in the embedded chunk text (the header is `[SOURCE | DATE | TYPE]`),
  so correcting it is a metadata rewrite — no re-embedding, no OpenAI cost.
- **One fantasy domain; `season` is the axis, not the domain name**: the fantasy corpus was split
  across `fantasy_football{,_2024,_2025,_2026}`, and since a domain *is* a chroma collection and
  `search_corpus` takes a single domain with no cross-domain search, `season=2026` on the default
  domain could not see the 2026 articles at all. Consolidated 2026-07-25 into `fantasy_football`
  (44,066 chunks, 1,523 rows). Per-season *config* grouping now lives on the entries:
  `FileEntry.season` / `ArticleEntry.season` override the domain's, so one domain holds several
  seasons of curated work. **Don't reintroduce a per-season domain** — it silently narrows search.
- **HTML files are extracted with trafilatura, not markdownify**: `parsers._extract_html` used to
  convert the whole document, so a saved real-world page brought its nav, search box, menus, footer
  and related-posts block into the corpus — ~600 of 2,800 words on a Reception Perception profile,
  and the boilerplate lands *first*, making the opening chunk of every such document site chrome.
  At a few hundred pages from one site that is a pile of near-identical junk chunks competing for
  retrieval. trafilatura is what the `articles:` path already used, so a page saved to disk and the
  same page fetched live now yield the same text; markdownify remains the fallback when no article
  body is found.
- **`files_from:` splices generated entries into a domain**: some corpus members are produced in
  bulk by another tool rather than curated by hand — the ~220 Reception Perception player profiles
  captured by `fantasy-data/scripts/fetch_rp.py --profiles`, which writes both the HTML and a
  `files:` list. `DomainConfig.files_from` lists YAML targets (resolved relative to the config file)
  whose `files:` are appended at load time, so `sources.yaml` stays the single record of what the
  corpus contains without burying it under generated text and one machine's absolute paths. A
  missing target raises rather than silently ingesting a smaller corpus than the config describes.
- **RP profiles are registered as `files`, not `articles`, and their season comes from the URL
  slug**: they are gated behind a paid subscription, so the fetcher captures the HTML once and `kb`
  parses the local copy — an `articles:` entry would re-fetch a paid site with a second copy of the
  session. And RP publishes a season's profiles the *following summer* (the Jordan Addison **2025**
  profile went up 2026-07-13), so `season_for_date` would file every one of them a year late.
  `FileEntry.season` carries the slug's year instead; prospect profiles use draft year - 1, matching
  the quantitative tables where the 2026 prospect data carries `Year=2025`.
- **`insights_fantasy_football` is an orphan collection**: 1,123 chunks, zero rows in kb.db, and no
  `season`/`published_at`/`source_type`/`title` metadata (only `analyst`). Invisible to `kb status`
  and to every season/date filter, but reachable if something passes that domain to `search_corpus`.
  Provenance unknown — don't treat it as part of the curated corpus.

## Integration

Reads from research-assistant's `ra.db` via direct sqlite3. Does not depend on research-assistant as a Python package. Joined query across `content_item`, `source`, and `domain_brief` tables.
