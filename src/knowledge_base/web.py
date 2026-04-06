"""Web URL fetching and article extraction."""

import logging
import re
from dataclasses import dataclass
from http.cookiejar import MozillaCookieJar
from urllib.request import Request, build_opener, HTTPCookieProcessor

logger = logging.getLogger(__name__)

_YOUTUBE_RE = re.compile(
    r"^https?://(?:www\.)?(?:youtube\.com|youtu\.be)/", re.IGNORECASE
)

MIN_WORD_COUNT = 50


class WebExtractionError(Exception):
    """Raised when article content cannot be extracted from a URL."""


@dataclass
class WebContent:
    text: str
    title: str
    author: str
    published_at: str


def is_youtube_url(url: str) -> bool:
    """Return True if the URL points to YouTube."""
    return bool(_YOUTUBE_RE.match(url))


def _fetch_with_cookies(url: str, cookies_path: str) -> str:
    """Fetch HTML using a Netscape cookies.txt file."""
    jar = MozillaCookieJar(cookies_path)
    jar.load(ignore_discard=True, ignore_expires=True)
    opener = build_opener(HTTPCookieProcessor(jar))
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with opener.open(req) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_and_extract(url: str, cookies_path: str | None = None) -> WebContent:
    """Fetch a web URL and extract article text and metadata.

    Uses trafilatura for content extraction and metadata parsing.
    When cookies_path is provided, fetches with authenticated session cookies.

    Raises WebExtractionError if content is empty or too thin.
    """
    import trafilatura

    if cookies_path:
        logger.info("Fetching with cookies: %s", url)
        html = _fetch_with_cookies(url, cookies_path)
    else:
        logger.info("Fetching: %s", url)
        html = trafilatura.fetch_url(url)

    if not html:
        raise WebExtractionError(
            f"Failed to fetch {url}. The page may require authentication. "
            "Try passing --cookies with a Netscape cookies.txt file, "
            "or save the page as HTML and use 'kb ingest file'."
        )

    text = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
    )

    if not text or len(text.split()) < MIN_WORD_COUNT:
        raise WebExtractionError(
            f"Could not extract sufficient article content from {url} "
            f"(got {len(text.split()) if text else 0} words). "
            "The page may be paywalled or require JavaScript. "
            "Try passing --cookies with a Netscape cookies.txt file, "
            "or save the page as HTML and use 'kb ingest file'."
        )

    metadata = trafilatura.extract_metadata(html)

    title = ""
    author = ""
    published_at = ""

    if metadata:
        title = metadata.title or ""
        author = metadata.author or ""
        if metadata.date:
            published_at = str(metadata.date)

    return WebContent(
        text=text,
        title=title,
        author=author,
        published_at=published_at,
    )
