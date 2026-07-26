"""File format parsers for text extraction."""

import re
from pathlib import Path


class UnsupportedFormatError(Exception):
    """Raised when a file format is not supported."""


SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm", ".md", ".txt", ".rtf"}

_FORMAT_MAP = {
    ".pdf": "pdf",
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".txt": "text",
    ".rtf": "rtf",
}


def detect_format(path: Path) -> str:
    ext = path.suffix.lower()
    if ext not in _FORMAT_MAP:
        raise UnsupportedFormatError(
            f"Unsupported format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return _FORMAT_MAP[ext]


def extract_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    fmt = detect_format(path)
    extractors = {
        "pdf": _extract_pdf,
        "html": _extract_html,
        "markdown": _extract_markdown,
        "text": _extract_text,
        "rtf": _extract_rtf,
    }
    return extractors[fmt](path)


def _extract_pdf(path: Path) -> str:
    import pymupdf

    doc = pymupdf.open(str(path))
    pages = [page.get_text() for page in doc]
    doc.close()
    return "\n\n".join(pages).strip()


def _extract_html(path: Path) -> str:
    """Extract article text from a saved HTML page.

    Uses trafilatura first — the same extractor the `articles:` path already uses in `web.py`,
    so a page saved to disk and the same page fetched live now yield the same text.

    markdownify converts the *whole document*, which for a real-world page means the nav, search
    box, logo, menu lists, footer and related-posts block ride along with the article. On a saved
    Reception Perception profile that is ~600 of 2,800 words, and — worse than the volume — the
    boilerplate comes *first*, so the opening chunk of every such document is site chrome. Ingest
    a few hundred pages from one site and the vector store fills with near-identical junk chunks
    competing for retrieval.

    Falls back to markdownify when trafilatura finds no article body (short or unusual pages),
    so nothing that used to parse stops parsing.
    """
    import trafilatura

    html = path.read_text(encoding="utf-8")
    text = trafilatura.extract(html, include_comments=False, include_tables=True)
    if text and text.strip():
        return text.strip()

    import markdownify

    return markdownify.markdownify(html).strip()


def _extract_markdown(path: Path) -> str:
    content = path.read_text(encoding="utf-8")
    # Strip YAML frontmatter if present
    if content.startswith("---"):
        match = re.match(r"^---\s*\n.*?\n---\s*\n?", content, re.DOTALL)
        if match:
            content = content[match.end() :]
    return content.strip()


def _extract_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def _extract_rtf(path: Path) -> str:
    from striprtf.striprtf import rtf_to_text

    rtf_content = path.read_text(encoding="utf-8")
    return rtf_to_text(rtf_content).strip()
