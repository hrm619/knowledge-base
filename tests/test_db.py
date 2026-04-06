from knowledge_base.db import (
    fetch_content_items,
    fetch_unsynced_content,
    is_synced,
    list_synced,
    mark_synced,
)


def test_mark_and_check_synced(kb_conn):
    assert not is_synced(kb_conn, "c1")
    mark_synced(kb_conn, "c1", "nfl", 10, "text-embedding-3-small", 500)
    assert is_synced(kb_conn, "c1")


def test_list_synced_by_domain(kb_conn):
    mark_synced(kb_conn, "c1", "nfl", 10, "text-embedding-3-small", 500)
    mark_synced(kb_conn, "c2", "economics", 5, "text-embedding-3-small", 500)

    all_synced = list_synced(kb_conn)
    assert len(all_synced) == 2

    nfl_synced = list_synced(kb_conn, "nfl")
    assert len(nfl_synced) == 1
    assert nfl_synced[0]["content_id"] == "c1"


def test_mark_synced_upserts(kb_conn):
    mark_synced(kb_conn, "c1", "nfl", 10, "text-embedding-3-small", 500)
    mark_synced(kb_conn, "c1", "nfl", 20, "text-embedding-3-small", 500)
    synced = list_synced(kb_conn)
    assert len(synced) == 1
    assert synced[0]["chunk_count"] == 20


def test_fetch_content_items(ra_conn):
    items = fetch_content_items(ra_conn)
    # Only c1 should return — c2 has word_count=0 and status=failed
    assert len(items) == 1
    assert items[0]["content_id"] == "c1"
    assert items[0]["domain_name"] == "fantasy_football"
    assert items[0]["trust_tier"] == "core"
    assert items[0]["author"] == "winks"


def test_fetch_content_items_filter_by_domain(ra_conn):
    items = fetch_content_items(ra_conn, domain_name="fantasy_football")
    assert len(items) == 1
    items = fetch_content_items(ra_conn, domain_name="nonexistent")
    assert len(items) == 0


def test_fetch_unsynced_content(ra_conn, kb_conn):
    unsynced = fetch_unsynced_content(ra_conn, kb_conn)
    assert len(unsynced) == 1

    mark_synced(kb_conn, "c1", "fantasy_football", 10, "text-embedding-3-small", 500)
    unsynced = fetch_unsynced_content(ra_conn, kb_conn)
    assert len(unsynced) == 0
