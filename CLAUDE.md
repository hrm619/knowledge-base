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
- **Embeddings**: OpenAI `text-embedding-3-small`, 1536 dimensions
- **Chunking**: 500 tokens, 50 overlap, sentence-boundary snapping, metadata headers prepended

## Integration

Reads from research-assistant's `ra.db` via direct sqlite3. Does not depend on research-assistant as a Python package. Joined query across `content_item`, `source`, and `domain_brief` tables.
