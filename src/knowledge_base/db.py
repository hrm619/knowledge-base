import sqlite3
from datetime import datetime, timezone
from pathlib import Path


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS vector_sync (
    content_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    embedding_model TEXT NOT NULL,
    chunk_size INTEGER NOT NULL,
    synced_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'success'
);

CREATE TABLE IF NOT EXISTS content_record (
    content_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    title TEXT NOT NULL,
    analyst TEXT NOT NULL,
    source_type TEXT NOT NULL,
    trust_tier TEXT NOT NULL,
    url TEXT DEFAULT '',
    published_at TEXT DEFAULT '',
    season INTEGER DEFAULT 0,
    content_tag TEXT DEFAULT '',
    raw_text_hash TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    ingested_at TEXT NOT NULL
);
"""

FETCH_CONTENT_SQL = """
SELECT
    ci.content_id, ci.source_id, ci.title, ci.author,
    ci.published_at, ci.raw_text, ci.word_count,
    s.source_type, s.url, s.trust_tier,
    db.domain_name
FROM content_item ci
JOIN source s ON ci.source_id = s.source_id
JOIN domain_brief db ON s.domain_id = db.domain_id
WHERE ci.processing_status = 'success'
  AND ci.word_count > 0
"""


def get_kb_connection(db_path: str = ":memory:") -> sqlite3.Connection:
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def migrate_kb(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_SQL)


def get_ra_connection(ra_db_path: str) -> sqlite3.Connection:
    path = Path(ra_db_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"research-assistant DB not found: {path}")
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def mark_synced(
    conn: sqlite3.Connection,
    content_id: str,
    domain: str,
    chunk_count: int,
    embedding_model: str,
    chunk_size: int,
) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO vector_sync
           (content_id, domain, chunk_count, embedding_model, chunk_size, synced_at, status)
           VALUES (?, ?, ?, ?, ?, ?, 'success')""",
        (
            content_id,
            domain,
            chunk_count,
            embedding_model,
            chunk_size,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()


def is_synced(conn: sqlite3.Connection, content_id: str) -> bool:
    row = conn.execute("SELECT 1 FROM vector_sync WHERE content_id = ?", (content_id,)).fetchone()
    return row is not None


def list_synced(conn: sqlite3.Connection, domain: str | None = None) -> list[dict]:
    if domain:
        rows = conn.execute("SELECT * FROM vector_sync WHERE domain = ?", (domain,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM vector_sync").fetchall()
    return [dict(r) for r in rows]


def fetch_content_items(ra_conn: sqlite3.Connection, domain_name: str | None = None) -> list[dict]:
    sql = FETCH_CONTENT_SQL
    params: list = []
    if domain_name:
        sql += " AND db.domain_name = ?"
        params.append(domain_name)
    rows = ra_conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def fetch_unsynced_content(
    ra_conn: sqlite3.Connection,
    kb_conn: sqlite3.Connection,
    domain_name: str | None = None,
) -> list[dict]:
    all_content = fetch_content_items(ra_conn, domain_name)
    return [c for c in all_content if not is_synced(kb_conn, c["content_id"])]


def insert_content_record(
    conn: sqlite3.Connection,
    content_id: str,
    domain: str,
    title: str,
    analyst: str,
    source_type: str,
    trust_tier: str,
    url: str,
    published_at: str,
    season: int,
    content_tag: str,
    raw_text_hash: str,
    word_count: int,
) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO content_record
           (content_id, domain, title, analyst, source_type, trust_tier,
            url, published_at, season, content_tag, raw_text_hash, word_count, ingested_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            content_id,
            domain,
            title,
            analyst,
            source_type,
            trust_tier,
            url,
            published_at,
            season,
            content_tag,
            raw_text_hash,
            word_count,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()


def get_content_by_hash(conn: sqlite3.Connection, raw_text_hash: str) -> dict | None:
    row = conn.execute("SELECT * FROM content_record WHERE raw_text_hash = ?", (raw_text_hash,)).fetchone()
    return dict(row) if row else None


def delete_content_record(conn: sqlite3.Connection, content_id: str) -> None:
    conn.execute("DELETE FROM content_record WHERE content_id = ?", (content_id,))
    conn.commit()
