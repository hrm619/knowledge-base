from knowledge_base.chunker import (
    Chunk,
    build_metadata_header,
    chunk_text,
    count_tokens,
    _split_sentences,
)


METADATA = {
    "content_id": "c1",
    "source_id": "s1",
    "analyst": "winks",
    "source_type": "youtube",
    "trust_tier": "core",
    "url": "https://example.com",
    "title": "Test Episode",
    "published_at": "2025-08-14",
    "domain": "fantasy_football",
    "season": 0,
    "positions": "",
}


def test_empty_text_returns_no_chunks():
    assert chunk_text("", METADATA) == []
    assert chunk_text("   ", METADATA) == []
    assert chunk_text(None, METADATA) == []


def test_short_text_produces_single_chunk():
    text = "This is a short sentence. It has very few tokens."
    chunks = chunk_text(text, METADATA, chunk_size=500)
    assert len(chunks) == 1
    assert chunks[0].chunk_count == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].content_id == "c1"


def test_metadata_header_prepended():
    text = "Some content about fantasy football."
    chunks = chunk_text(text, METADATA, chunk_size=500)
    assert len(chunks) == 1
    assert chunks[0].text.startswith("[SOURCE: winks | DATE: 2025-08-14 | TYPE: youtube]")
    assert "Some content about fantasy football." in chunks[0].text


def test_build_metadata_header():
    header = build_metadata_header("barrett", "2025-07-01", "substack")
    assert header == "[SOURCE: barrett | DATE: 2025-07-01 | TYPE: substack]"


def test_build_metadata_header_none_date():
    header = build_metadata_header("winks", None, "youtube")
    assert "unknown" in header


def test_multiple_chunks_produced_for_long_text():
    # Generate text that exceeds 500 tokens
    sentences = [f"Sentence number {i} contains some words about fantasy football analysis." for i in range(80)]
    text = " ".join(sentences)
    chunks = chunk_text(text, METADATA, chunk_size=100, chunk_overlap=20, tolerance=20)
    assert len(chunks) > 1
    # All chunks should have correct chunk_count
    for c in chunks:
        assert c.chunk_count == len(chunks)


def test_chunk_count_backfilled():
    sentences = [f"This is sentence {i} with enough words." for i in range(50)]
    text = " ".join(sentences)
    chunks = chunk_text(text, METADATA, chunk_size=100, chunk_overlap=10, tolerance=20)
    for c in chunks:
        assert c.chunk_count == len(chunks)
        assert c.metadata["chunk_count"] == len(chunks)


def test_no_none_in_metadata():
    meta = {**METADATA, "published_at": None}
    text = "A simple sentence about football."
    chunks = chunk_text(text, meta, chunk_size=500)
    assert len(chunks) == 1
    for v in chunks[0].metadata.values():
        assert v is not None


def test_split_sentences():
    text = "First sentence. Second sentence! Third sentence? Fourth."
    sentences = _split_sentences(text)
    assert len(sentences) == 4
    assert sentences[0] == "First sentence."
    assert sentences[1] == "Second sentence!"
    assert sentences[2] == "Third sentence?"
    assert sentences[3] == "Fourth."


def test_count_tokens():
    tokens = count_tokens("hello world")
    assert isinstance(tokens, int)
    assert tokens > 0


def test_word_count_populated():
    text = "One two three four five. Six seven eight nine ten."
    chunks = chunk_text(text, METADATA, chunk_size=500)
    assert len(chunks) == 1
    assert chunks[0].word_count == 10
    assert chunks[0].metadata["word_count"] == 10
