from unittest.mock import MagicMock

from knowledge_base.chunker import Chunk
from knowledge_base.embedder import (
    embed_chunks,
    get_or_create_collection,
    store_chunks,
    delete_chunks_for_content,
)


def _make_chunk(chunk_id: str = "ch1", content_id: str = "c1", text: str = "test") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        content_id=content_id,
        text=text,
        chunk_index=0,
        chunk_count=1,
        word_count=1,
        metadata={
            "content_id": content_id,
            "source_id": "s1",
            "analyst": "winks",
            "source_type": "youtube",
            "trust_tier": "core",
            "url": "https://example.com",
            "title": "Test",
            "published_at": "2025-08-14",
            "domain": "fantasy_football",
            "chunk_index": 0,
            "chunk_count": 1,
            "word_count": 1,
            "season": 0,
            "positions": "",
        },
    )


def test_embed_chunks_calls_openai(mock_openai_client):
    chunks = [_make_chunk("ch1"), _make_chunk("ch2")]
    # Mock returns 2 embeddings
    emb1 = MagicMock()
    emb1.embedding = [0.1] * 10
    emb2 = MagicMock()
    emb2.embedding = [0.2] * 10
    mock_openai_client.embeddings.create.return_value.data = [emb1, emb2]

    result = embed_chunks(chunks, mock_openai_client, model="test-model", batch_size=10)
    assert len(result) == 2
    assert result[0] == [0.1] * 10
    mock_openai_client.embeddings.create.assert_called_once()


def test_store_chunks_adds_to_collection(chroma_collection):
    chunks = [_make_chunk(chunk_id="ch1"), _make_chunk(chunk_id="ch2")]
    embeddings = [[0.1] * 10, [0.2] * 10]

    store_chunks(chunks, embeddings, chroma_collection)

    result = chroma_collection.get(ids=["ch1", "ch2"], include=["metadatas", "documents"])
    assert len(result["ids"]) == 2
    assert result["metadatas"][0]["analyst"] == "winks"
    assert "test" in result["documents"][0]


def test_get_or_create_collection_idempotent(chroma_client):
    c1 = get_or_create_collection(chroma_client, "test_domain")
    c2 = get_or_create_collection(chroma_client, "test_domain")
    assert c1.name == c2.name


def test_delete_chunks_for_content(chroma_collection):
    chunks = [_make_chunk("ch1", "c1"), _make_chunk("ch2", "c1")]
    embeddings = [[0.1] * 10, [0.2] * 10]
    store_chunks(chunks, embeddings, chroma_collection)

    assert chroma_collection.count() == 2
    delete_chunks_for_content("c1", chroma_collection)
    assert chroma_collection.count() == 0
