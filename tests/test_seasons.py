"""Season derivation from publication date."""

import pytest

from knowledge_base.seasons import UNKNOWN_SEASON, season_for_date


@pytest.mark.parametrize(
    ("published_at", "expected"),
    [
        # March pivots to the upcoming season; Jan/Feb stays with the one ending.
        ("2026-02-28", 2025),
        ("2026-03-01", 2026),
        ("2025-02-28", 2024),
        ("2025-03-01", 2025),
        # The three seasons that were all stamped 2025 in the fantasy_football domain.
        ("2024-12-04", 2024),
        ("2025-09-14", 2025),
        ("2026-07-25", 2026),
        # Datetime-ish values still resolve on their date prefix.
        ("2026-07-25T14:16:32Z", 2026),
    ],
)
def test_season_for_date(published_at: str, expected: int) -> None:
    assert season_for_date(published_at) == expected


@pytest.mark.parametrize("published_at", ["", None, "not-a-date", "2026-13-01"])
def test_unparseable_date_is_unknown_not_a_guess(published_at: str | None) -> None:
    assert season_for_date(published_at) == UNKNOWN_SEASON
