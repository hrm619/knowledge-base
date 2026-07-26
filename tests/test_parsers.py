from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from knowledge_base.parsers import (
    detect_format,
    extract_text,
    UnsupportedFormatError,
)


def test_detect_format_pdf():
    assert detect_format(Path("file.pdf")) == "pdf"


def test_detect_format_html():
    assert detect_format(Path("file.html")) == "html"
    assert detect_format(Path("file.htm")) == "html"


def test_detect_format_markdown():
    assert detect_format(Path("file.md")) == "markdown"


def test_detect_format_text():
    assert detect_format(Path("file.txt")) == "text"


def test_detect_format_rtf():
    assert detect_format(Path("file.rtf")) == "rtf"


def test_detect_format_unsupported():
    with pytest.raises(UnsupportedFormatError):
        detect_format(Path("file.docx"))


def test_extract_text_txt(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("Hello world")
    assert extract_text(f) == "Hello world"


def test_extract_text_md_strips_frontmatter(tmp_path):
    f = tmp_path / "test.md"
    f.write_text("---\ntitle: Test\nauthor: me\n---\n\nBody content here.")
    result = extract_text(f)
    assert "Body content here." in result
    assert "title: Test" not in result


def test_extract_text_md_no_frontmatter(tmp_path):
    f = tmp_path / "test.md"
    f.write_text("# Heading\n\nBody content.")
    result = extract_text(f)
    assert "# Heading" in result
    assert "Body content." in result


def test_extract_text_html(tmp_path):
    f = tmp_path / "test.html"
    f.write_text("<h1>Title</h1><p>Content paragraph.</p>")
    result = extract_text(f)
    assert "Title" in result
    assert "Content paragraph." in result


def test_extract_text_file_not_found():
    with pytest.raises(FileNotFoundError):
        extract_text(Path("/nonexistent/file.txt"))


def test_extract_text_pdf(tmp_path):
    """Test PDF extraction with a mock."""
    f = tmp_path / "test.pdf"
    f.write_bytes(b"fake pdf")

    mock_page = MagicMock()
    mock_page.get_text.return_value = "PDF content here"
    mock_doc = MagicMock()
    mock_doc.__iter__ = MagicMock(return_value=iter([mock_page]))
    mock_doc.close = MagicMock()

    mock_pymupdf = MagicMock()
    mock_pymupdf.open.return_value = mock_doc

    with patch.dict("sys.modules", {"pymupdf": mock_pymupdf}):
        result = extract_text(f)
    assert result == "PDF content here"


class TestHtmlArticleExtraction:
    """HTML files go through trafilatura so site chrome stays out of the corpus."""

    PAGE = """<html><head><title>T</title></head><body>
      <nav><a href="/a">WR Profiles</a><a href="/b">RB Profiles</a>Hit enter to search or ESC to close</nav>
      <article><p>%s</p></article>
      <footer>Copyright Reception Perception. All rights reserved.</footer>
    </body></html>"""

    def test_navigation_and_footer_are_dropped(self, tmp_path):
        body = " ".join(["The receiver won against press coverage on a majority of his routes."] * 12)
        path = tmp_path / "profile.html"
        path.write_text(self.PAGE % body)

        text = extract_text(path)

        assert "press coverage" in text
        assert "Hit enter to search" not in text
        assert "All rights reserved" not in text

    def test_falls_back_when_no_article_body_is_found(self, tmp_path):
        path = tmp_path / "tiny.html"
        path.write_text("<html><body><p>Short note</p></body></html>")

        text = extract_text(path)

        assert "Short note" in text
