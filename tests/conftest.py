import sqlite3
from unittest.mock import MagicMock

import chromadb
import pytest

from knowledge_base.config import Settings
from knowledge_base.db import get_kb_connection, migrate_kb

# RA schema copied as a constant — we do NOT import from research-assistant.
RA_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS domain_brief (
    domain_id TEXT PRIMARY KEY,
    domain_name TEXT NOT NULL,
    market_type TEXT NOT NULL,
    created_at TEXT NOT NULL,
    brief_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft'
);

CREATE TABLE IF NOT EXISTS source (
    source_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    url TEXT NOT NULL,
    author TEXT NOT NULL,
    domain_id TEXT NOT NULL REFERENCES domain_brief(domain_id),
    trust_tier TEXT NOT NULL,
    added_at TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS content_item (
    content_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES source(source_id),
    ingested_at TEXT NOT NULL,
    content_type TEXT NOT NULL,
    title TEXT NOT NULL,
    author TEXT NOT NULL,
    published_at TEXT,
    raw_text TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    format_metadata TEXT NOT NULL,
    processing_status TEXT NOT NULL,
    error_detail TEXT
);
"""

SAMPLE_TEXT = (
    "The offensive coordinator change is the single biggest factor in year-over-year "
    "fantasy production volatility. When a new OC installs a new scheme, the target "
    "distribution shifts dramatically. Slot receivers in year two of an OC tenure see "
    "a 15% increase in target share compared to year one. This is because the OC has "
    "had time to tailor the scheme to personnel. Running backs are the most affected "
    "position group in OC transitions. The bellcow role often disappears in favor of "
    "committee approaches in year one of a new scheme. Pass catchers who were heavily "
    "featured under the old OC may see their usage cut in half. However, by year two "
    "the new OC typically identifies his preferred weapons and usage stabilizes. "
    "Historical data from 2014 to 2024 shows this pattern holds across all 32 NFL "
    "teams. The key takeaway is that year-one OC change players should be discounted "
    "in fantasy drafts while year-two OC stability players should be targeted."
)


def _seed_test_data(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO domain_brief VALUES (?, ?, ?, ?, ?, ?)",
        ("d1", "fantasy_football", "fantasy", "2026-01-01T00:00:00Z", "{}", "active"),
    )
    conn.execute(
        "INSERT INTO source VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("s1", "youtube", "https://youtube.com/watch?v=abc", "winks", "d1", "core", "2026-01-01T00:00:00Z", 1),
    )
    conn.execute(
        "INSERT INTO content_item VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "c1",
            "s1",
            "2026-01-01T00:00:00Z",
            "transcript",
            "OC Tendency Effects on Fantasy",
            "winks",
            "2025-08-14",
            SAMPLE_TEXT,
            len(SAMPLE_TEXT.split()),
            "{}",
            "success",
            None,
        ),
    )
    conn.execute(
        "INSERT INTO content_item VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "c2",
            "s1",
            "2026-01-02T00:00:00Z",
            "transcript",
            "Failed Ingestion",
            "winks",
            "2025-08-15",
            "",
            0,
            "{}",
            "failed",
            "transcription error",
        ),
    )
    conn.commit()


@pytest.fixture
def settings():
    return Settings(
        openai_api_key="test-key",
        ra_db_path=":memory:",
        kb_db_path=":memory:",
        chroma_persist_dir="",
    )


@pytest.fixture
def kb_conn():
    conn = get_kb_connection(":memory:")
    migrate_kb(conn)
    return conn


@pytest.fixture
def ra_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(RA_SCHEMA_SQL)
    _seed_test_data(conn)
    return conn


@pytest.fixture
def chroma_client():
    return chromadb.Client()


@pytest.fixture
def chroma_collection(chroma_client):
    return chroma_client.get_or_create_collection("test_domain", metadata={"hnsw:space": "cosine"})


@pytest.fixture
def mock_openai_client():
    client = MagicMock()
    embedding_obj = MagicMock()
    embedding_obj.embedding = [0.1] * 1536
    response = MagicMock()
    response.data = [embedding_obj]
    client.embeddings.create.return_value = response
    return client
