import logging

import chromadb
import openai

from knowledge_base.chunker import Chunk

logger = logging.getLogger(__name__)


def get_openai_client(api_key: str) -> openai.OpenAI:
    return openai.OpenAI(api_key=api_key)


def get_chroma_client(persist_dir: str) -> chromadb.ClientAPI:
    # PersistentClient is a factory function, not a type — annotate with the
    # ClientAPI interface it returns (also what run_batch/search consume).
    return chromadb.PersistentClient(path=persist_dir)


def get_or_create_collection(client: chromadb.ClientAPI, domain: str) -> chromadb.Collection:
    return client.get_or_create_collection(
        name=domain,
        metadata={"hnsw:space": "cosine"},
    )


def embed_chunks(
    chunks: list[Chunk],
    client: openai.OpenAI,
    model: str = "text-embedding-3-small",
    batch_size: int = 100,
) -> list[list[float]]:
    embeddings: list[list[float]] = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c.text for c in batch]
        response = client.embeddings.create(input=texts, model=model)
        embeddings.extend([item.embedding for item in response.data])
        logger.info(
            "Embedded batch %d/%d (%d chunks)",
            i // batch_size + 1,
            (len(chunks) + batch_size - 1) // batch_size,
            len(batch),
        )
    return embeddings


def store_chunks(
    chunks: list[Chunk],
    embeddings: list[list[float]],
    collection: chromadb.Collection,
) -> None:
    collection.add(
        ids=[c.chunk_id for c in chunks],
        # chromadb types `embeddings` invariantly (list[Sequence[int | float]]); our
        # list[list[float]] is structurally valid but trips list invariance, not a real bug.
        embeddings=embeddings,  # ty: ignore[invalid-argument-type]
        documents=[c.text for c in chunks],
        metadatas=[c.metadata for c in chunks],
    )
    logger.info("Stored %d chunks in collection '%s'", len(chunks), collection.name)


def delete_chunks_for_content(content_id: str, collection: chromadb.Collection) -> None:
    collection.delete(where={"content_id": content_id})
