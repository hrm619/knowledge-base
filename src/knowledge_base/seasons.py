"""Derive the NFL season a piece of content pertains to from its publication date.

A continuously-publishing channel crosses season boundaries, so a season declared
once per domain in the config is a constant where a variable is needed — it was
stamping every video in `fantasy_football` as 2025, from Dec 2024 through Jul 2026.
Derive it from `published_at` instead: season is a function of publication date,
not an independent fact worth declaring.
"""

from datetime import datetime

# March: fantasy coverage pivots to the next season once the Super Bowl is played,
# so March-onward content is about the upcoming season while Jan/Feb content still
# belongs to the season just ending. Kickoff (September) would be the wrong cut —
# it would file a whole offseason of next-season preview under the previous year.
SEASON_START_MONTH = 3

# The codebase's sentinel for "no season known" (see `kb ingest --season` default).
UNKNOWN_SEASON = 0


def season_for_date(published_at: str | None) -> int:
    """Return the NFL season for a `YYYY-MM-DD` publication date.

    Returns `UNKNOWN_SEASON` when the date is missing or unparseable rather than
    guessing — an absent date is common for web articles and a wrong season label
    is worse than an honestly empty one.
    """
    if not published_at:
        return UNKNOWN_SEASON
    try:
        published = datetime.strptime(published_at[:10], "%Y-%m-%d")
    except ValueError:
        return UNKNOWN_SEASON
    return published.year if published.month >= SEASON_START_MONTH else published.year - 1
