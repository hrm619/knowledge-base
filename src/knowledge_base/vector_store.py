from dataclasses import dataclass

import chromadb
import openai


@dataclass
class SearchResult:
    chunk_id: str
    content_id: str
    text: str
    distance: float
    metadata: dict


def search(
    query: str,
    collection: chromadb.Collection,
    client: openai.OpenAI,
    model: str = "text-embedding-3-small",
    top_k: int = 5,
    where: dict | None = None,
) -> list[SearchResult]:
    response = client.embeddings.create(input=[query], model=model)
    query_embedding = response.data[0].embedding

    kwargs: dict = {
        "query_embeddings": [query_embedding],
        "n_results": top_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        kwargs["where"] = where

    results = collection.query(**kwargs)

    search_results: list[SearchResult] = []
    if not results["ids"] or not results["ids"][0]:
        return search_results

    for i, chunk_id in enumerate(results["ids"][0]):
        meta = results["metadatas"][0][i] if results["metadatas"] else {}
        search_results.append(
            SearchResult(
                chunk_id=chunk_id,
                # chromadb metadata values are str|int|float|bool — coerce to the
                # str/dict the dataclass declares rather than trusting the loose stub.
                content_id=str(meta.get("content_id", "")),
                text=results["documents"][0][i] if results["documents"] else "",
                distance=results["distances"][0][i] if results["distances"] else 0.0,
                metadata=dict(meta),
            )
        )

    return search_results


def build_where_filter(
    analyst: str | None = None,
    trust_tier: str | None = None,
    source_type: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    season: int | None = None,
    content_tag: str | None = None,
) -> dict | None:
    conditions: list[dict] = []

    if analyst:
        conditions.append({"analyst": analyst})
    if trust_tier:
        conditions.append({"trust_tier": trust_tier})
    if source_type:
        conditions.append({"source_type": source_type})
    if date_from:
        conditions.append({"published_at": {"$gte": date_from}})
    if date_to:
        conditions.append({"published_at": {"$lte": date_to}})
    if season is not None:
        conditions.append({"season": season})
    if content_tag:
        conditions.append({"content_tag": content_tag})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}
