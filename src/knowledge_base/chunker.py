import re
from dataclasses import dataclass, field
from uuid import uuid4

import tiktoken


@dataclass
class Chunk:
    chunk_id: str
    content_id: str
    text: str
    chunk_index: int
    chunk_count: int
    word_count: int
    metadata: dict = field(default_factory=dict)


_encoding: tiktoken.Encoding | None = None


def _get_encoding() -> tiktoken.Encoding:
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.get_encoding("cl100k_base")
    return _encoding


def count_tokens(text: str) -> int:
    return len(_get_encoding().encode(text))


def build_metadata_header(analyst: str, published_at: str | None, source_type: str) -> str:
    date_part = published_at or "unknown"
    return f"[SOURCE: {analyst} | DATE: {date_part} | TYPE: {source_type}]"


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences on terminal punctuation + whitespace or newlines."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [s.strip() for s in parts if s.strip()]


def _sentence_token_counts(sentences: list[str]) -> list[int]:
    enc = _get_encoding()
    return [len(enc.encode(s)) for s in sentences]


def chunk_text(
    text: str | None,
    metadata: dict,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    tolerance: int = 50,
) -> list[Chunk]:
    if not text or not text.strip():
        return []

    header = build_metadata_header(
        analyst=metadata.get("analyst", ""),
        published_at=metadata.get("published_at"),
        source_type=metadata.get("source_type", ""),
    )
    header_tokens = count_tokens(header + "\n\n")
    budget = max(chunk_size - header_tokens, 50)

    sentences = _split_sentences(text)
    if not sentences:
        return []

    sent_tokens = _sentence_token_counts(sentences)
    chunks: list[Chunk] = []
    start = 0

    while start < len(sentences):
        # Accumulate sentences until we reach the budget window
        end = start
        total = 0
        while end < len(sentences):
            cost = sent_tokens[end] + (1 if end > start else 0)
            if total + cost > budget + tolerance and end > start:
                break
            total += cost
            end += 1
            if total >= budget - tolerance:
                break

        chunk_body = " ".join(sentences[start:end])
        chunk_text_full = f"{header}\n\n{chunk_body}"

        chunk_meta = {**metadata}
        chunk_meta["chunk_index"] = len(chunks)
        chunk_meta["chunk_count"] = 0
        chunk_meta["word_count"] = len(chunk_body.split())
        for k, v in chunk_meta.items():
            if v is None:
                chunk_meta[k] = ""

        chunks.append(
            Chunk(
                chunk_id=str(uuid4()),
                content_id=metadata.get("content_id", ""),
                text=chunk_text_full,
                chunk_index=len(chunks),
                chunk_count=0,
                word_count=len(chunk_body.split()),
                metadata=chunk_meta,
            )
        )

        if end >= len(sentences):
            break

        # Compute next start with overlap.
        # Walk backwards from end to collect ~chunk_overlap tokens.
        overlap_start = end
        overlap_accum = 0
        for j in range(end - 1, start, -1):
            if overlap_accum + sent_tokens[j] > chunk_overlap:
                break
            overlap_accum += sent_tokens[j]
            overlap_start = j

        # Must advance past previous start to avoid infinite loop.
        if overlap_start <= start:
            overlap_start = start + 1

        start = overlap_start

    # Backfill chunk_count
    total_chunks = len(chunks)
    for c in chunks:
        c.chunk_count = total_chunks
        c.metadata["chunk_count"] = total_chunks

    return chunks
