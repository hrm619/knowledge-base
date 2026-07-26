# knowledge-base

The corpus store in [quant-edge](https://github.com/hrm619/quant-edge), a local
fantasy-football research system: ingests podcasts, articles, and film profiles, chunks and
embeds them via OpenAI, and stores them in ChromaDB for semantic search. `quant-edge-mcp` reads
it read-only through `search_corpus` and serves it to Claude.

`domain` is a first-class axis throughout — this repo is already subject-neutral; only
`seasons.py`'s season-pivot logic is football-specific.

## What you get

```bash
kb ingest url <URL> --analyst NAME --trust-tier TIER --domain NAME   # YouTube or web article
kb ingest file <PATH> --analyst NAME --trust-tier TIER --domain NAME --title TITLE
kb ingest batch --config sources.yaml [--domain NAME] [--dry-run]    # batch ingest from YAML
kb search "query" [--domain NAME] [--analyst NAME]                    # semantic search
kb status [--domain NAME]                                             # sync status
```

`ingest url` auto-detects YouTube vs web URLs (caption-first for YouTube — cheaper and more
reliable than Whisper). For paywalled articles, pass `--cookies path/to/cookies.txt` (Netscape
format).

## Data

**Data lives outside the repo**, shared by stable path with `quant-edge-mcp`:

- `~/.knowledge-base/chroma` — the embedded corpus (chroma is authoritative for search/filtering)
- `~/.knowledge-base/kb.db` — sync bookkeeping

`scripts/backup_corpus.sh [dest_dir]` (default `~/.knowledge-base-backups`) tars the whole
directory. Rebuilding chroma from scratch means re-spending real OpenAI embedding budget, so
run this before anything that touches the store wholesale.

## Setup

```bash
uv sync --extra dev
```

Requires `OPENAI_API_KEY` in `.env` (gitignored) for embedding.

## Development

```bash
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run ty check src/ tests/
uv run pytest
```

See `CLAUDE.md` for working notes and architecture detail.
