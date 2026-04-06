from unittest.mock import patch, MagicMock

import pytest

from knowledge_base.web import (
    WebContent,
    WebExtractionError,
    fetch_and_extract,
    is_youtube_url,
)


class TestIsYoutubeUrl:
    def test_youtube_watch(self):
        assert is_youtube_url("https://www.youtube.com/watch?v=abc123")

    def test_youtube_short(self):
        assert is_youtube_url("https://youtu.be/abc123")

    def test_youtube_channel(self):
        assert is_youtube_url("https://www.youtube.com/@LateRoundFF")

    def test_youtube_no_www(self):
        assert is_youtube_url("https://youtube.com/watch?v=abc")

    def test_youtube_http(self):
        assert is_youtube_url("http://youtube.com/watch?v=abc")

    def test_non_youtube(self):
        assert not is_youtube_url("https://www.fantasypoints.com/nfl/articles/2025/test")

    def test_non_youtube_blog(self):
        assert not is_youtube_url("https://underdognetwork.com/football/article")

    def test_empty_string(self):
        assert not is_youtube_url("")


SAMPLE_HTML = """
<html>
<head>
    <meta property="og:title" content="Test Article Title" />
    <meta name="author" content="Scott Barrett" />
    <meta property="article:published_time" content="2025-03-15" />
</head>
<body>
<nav>Navigation stuff</nav>
<article>
    <p>This is the main article content about fantasy football analysis.
    It contains enough words to pass the minimum threshold for extraction.
    We need at least fifty words of content to avoid the thin content error.
    Running backs are the most volatile position in fantasy football drafts.
    Offensive coordinator changes drive the biggest year-over-year swings.</p>
</article>
<footer>Footer stuff</footer>
</body>
</html>
"""


@patch("trafilatura.extract_metadata")
@patch("trafilatura.extract")
@patch("trafilatura.fetch_url")
def test_fetch_and_extract_success(mock_fetch, mock_extract, mock_metadata):
    mock_fetch.return_value = SAMPLE_HTML
    mock_extract.return_value = (
        "This is the main article content about fantasy football analysis. "
        "It contains enough words to pass the minimum threshold for extraction. "
        "We need at least fifty words of content to avoid the thin content error. "
        "Running backs are the most volatile position in fantasy football drafts. "
        "Offensive coordinator changes drive the biggest year-over-year swings."
    )
    meta = MagicMock()
    meta.title = "Test Article Title"
    meta.author = "Scott Barrett"
    meta.date = "2025-03-15"
    mock_metadata.return_value = meta

    result = fetch_and_extract("https://example.com/article")

    assert isinstance(result, WebContent)
    assert "fantasy football" in result.text
    assert result.title == "Test Article Title"
    assert result.author == "Scott Barrett"
    assert result.published_at == "2025-03-15"
    mock_fetch.assert_called_once_with("https://example.com/article")


@patch("trafilatura.extract")
@patch("trafilatura.fetch_url")
def test_fetch_and_extract_empty_html_raises(mock_fetch, mock_extract):
    mock_fetch.return_value = None

    with pytest.raises(WebExtractionError, match="Failed to fetch"):
        fetch_and_extract("https://example.com/paywalled")


@patch("trafilatura.extract_metadata")
@patch("trafilatura.extract")
@patch("trafilatura.fetch_url")
def test_fetch_and_extract_thin_content_raises(mock_fetch, mock_extract, mock_metadata):
    mock_fetch.return_value = "<html><body>Short</body></html>"
    mock_extract.return_value = "Only a few words here."

    with pytest.raises(WebExtractionError, match="Could not extract sufficient"):
        fetch_and_extract("https://example.com/thin")


@patch("trafilatura.extract_metadata")
@patch("trafilatura.extract")
@patch("trafilatura.fetch_url")
def test_fetch_and_extract_none_extraction_raises(mock_fetch, mock_extract, mock_metadata):
    mock_fetch.return_value = "<html><body></body></html>"
    mock_extract.return_value = None

    with pytest.raises(WebExtractionError, match="Could not extract sufficient"):
        fetch_and_extract("https://example.com/empty")


@patch("trafilatura.extract_metadata")
@patch("trafilatura.extract")
@patch("trafilatura.fetch_url")
def test_fetch_and_extract_no_metadata(mock_fetch, mock_extract, mock_metadata):
    mock_fetch.return_value = SAMPLE_HTML
    mock_extract.return_value = " ".join(["word"] * 60)
    mock_metadata.return_value = None

    result = fetch_and_extract("https://example.com/no-meta")

    assert result.title == ""
    assert result.author == ""
    assert result.published_at == ""


@patch("trafilatura.extract_metadata")
@patch("trafilatura.extract")
@patch("knowledge_base.web._fetch_with_cookies")
def test_fetch_and_extract_with_cookies(mock_cookie_fetch, mock_extract, mock_metadata):
    mock_cookie_fetch.return_value = SAMPLE_HTML
    mock_extract.return_value = " ".join(["word"] * 60)
    meta = MagicMock()
    meta.title = "Paywalled Article"
    meta.author = "Author"
    meta.date = "2025-01-01"
    mock_metadata.return_value = meta

    result = fetch_and_extract(
        "https://example.com/paywalled",
        cookies_path="/path/to/cookies.txt",
    )

    assert result.title == "Paywalled Article"
    mock_cookie_fetch.assert_called_once_with(
        "https://example.com/paywalled", "/path/to/cookies.txt"
    )
