from unittest.mock import MagicMock

from knowledge_base.chunker import Chunk
from knowledge_base.embedder import store_chunks
from knowledge_base.vector_store import SearchResult, build_where_filter, search


def _seed_collection(collection, n=3):
    """Seed a collection with n chunks and known embeddings."""
    chunks = []
    embeddings = []
    for i in range(n):
        chunks.append(
            Chunk(
                chunk_id=f"ch{i}",
                content_id=f"c{i}",
                text=f"Chunk {i} about fantasy football.",
                chunk_index=i,
                chunk_count=n,
                word_count=5,
                metadata={
                    "content_id": f"c{i}",
                    "source_id": "s1",
                    "analyst": "winks" if i % 2 == 0 else "barrett",
                    "source_type": "youtube",
                    "trust_tier": "core",
                    "url": "https://example.com",
                    "title": f"Episode {i}",
                    "published_at": f"2025-08-{14 + i:02d}",
                    "domain": "fantasy_football",
                    "chunk_index": i,
                    "chunk_count": n,
                    "word_count": 5,
                    "season": 2025,
                    "positions": "",
                },
            )
        )
        # Each embedding differs slightly so distance ordering is deterministic
        emb = [0.0] * 10
        emb[i] = 1.0
        embeddings.append(emb)
    store_chunks(chunks, embeddings, collection)
    return chunks, embeddings


def test_search_returns_results(chroma_collection, mock_openai_client):
    _seed_collection(chroma_collection)
    # Mock query embedding close to chunk 0
    emb = [0.0] * 10
    emb[0] = 1.0
    mock_openai_client.embeddings.create.return_value.data[0].embedding = emb

    results = search(
        query="fantasy football",
        collection=chroma_collection,
        client=mock_openai_client,
        top_k=2,
    )
    assert len(results) == 2
    assert isinstance(results[0], SearchResult)
    assert results[0].chunk_id == "ch0"  # closest to query embedding


def test_search_with_analyst_filter(chroma_collection, mock_openai_client):
    _seed_collection(chroma_collection)
    emb = [0.0] * 10
    emb[0] = 1.0
    mock_openai_client.embeddings.create.return_value.data[0].embedding = emb

    where = build_where_filter(analyst="barrett")
    results = search(
        query="test",
        collection=chroma_collection,
        client=mock_openai_client,
        top_k=5,
        where=where,
    )
    for r in results:
        assert r.metadata["analyst"] == "barrett"


def test_search_empty_collection(chroma_client, mock_openai_client):
    empty = chroma_client.get_or_create_collection("empty_collection")
    emb = [0.0] * 10
    mock_openai_client.embeddings.create.return_value.data[0].embedding = emb
    results = search(
        query="anything",
        collection=empty,
        client=mock_openai_client,
        top_k=5,
    )
    assert results == []


def test_build_where_filter_single():
    f = build_where_filter(analyst="winks")
    assert f == {"analyst": "winks"}


def test_build_where_filter_multiple():
    f = build_where_filter(analyst="winks", trust_tier="core")
    assert f == {"$and": [{"analyst": "winks"}, {"trust_tier": "core"}]}


def test_build_where_filter_date_range():
    f = build_where_filter(date_from="2025-01-01", date_to="2025-12-31")
    assert "$and" in f
    conditions = f["$and"]
    assert {"published_at": {"$gte": "2025-01-01"}} in conditions
    assert {"published_at": {"$lte": "2025-12-31"}} in conditions


def test_build_where_filter_content_tag():
    f = build_where_filter(content_tag="preview")
    assert f == {"content_tag": "preview"}


def test_build_where_filter_content_tag_combined():
    f = build_where_filter(analyst="winks", content_tag="evergreen")
    assert f == {"$and": [{"analyst": "winks"}, {"content_tag": "evergreen"}]}


def test_build_where_filter_none():
    assert build_where_filter() is None
