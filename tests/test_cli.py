from unittest.mock import patch, MagicMock

from click.testing import CliRunner

from knowledge_base.cli import cli


@patch("knowledge_base.cli.get_settings")
@patch("knowledge_base.cli.get_kb_connection")
@patch("knowledge_base.cli.migrate_kb")
@patch("knowledge_base.cli.get_ra_connection")
@patch("knowledge_base.cli.fetch_content_items")
@patch("knowledge_base.cli.list_synced")
def test_status_shows_counts(
    mock_synced, mock_fetch, mock_ra_conn, mock_migrate, mock_kb_conn, mock_settings
):
    mock_settings.return_value = MagicMock(
        kb_db_path=":memory:", ra_db_path=":memory:", log_level="WARNING"
    )
    mock_kb_conn.return_value = MagicMock()
    mock_fetch.return_value = [{"content_id": "c1"}, {"content_id": "c2"}]
    mock_synced.return_value = [
        {"content_id": "c1", "domain": "nfl", "chunk_count": 10}
    ]

    runner = CliRunner()
    result = runner.invoke(cli, ["status"])
    assert result.exit_code == 0
    assert "2" in result.output  # 2 total
    assert "1" in result.output  # 1 synced


@patch("knowledge_base.cli.get_settings")
@patch("knowledge_base.cli.get_kb_connection")
@patch("knowledge_base.cli.migrate_kb")
@patch("knowledge_base.cli.get_ra_connection")
@patch("knowledge_base.cli.fetch_unsynced_content")
def test_backfill_dry_run(
    mock_unsynced, mock_ra_conn, mock_migrate, mock_kb_conn, mock_settings
):
    mock_settings.return_value = MagicMock(
        kb_db_path=":memory:", ra_db_path=":memory:", log_level="WARNING"
    )
    mock_kb_conn.return_value = MagicMock()
    mock_unsynced.return_value = [
        {
            "content_id": "c1",
            "title": "Test Episode",
            "word_count": 500,
            "source_type": "youtube",
            "domain_name": "fantasy_football",
        }
    ]

    runner = CliRunner()
    result = runner.invoke(cli, ["backfill", "--dry-run"])
    assert result.exit_code == 0
    assert "Test Episode" in result.output
    assert "1 content item(s)" in result.output


@patch("knowledge_base.cli.get_settings")
@patch("knowledge_base.cli.get_kb_connection")
@patch("knowledge_base.cli.migrate_kb")
@patch("knowledge_base.cli.get_ra_connection")
@patch("knowledge_base.cli.fetch_unsynced_content")
def test_backfill_no_content(
    mock_unsynced, mock_ra_conn, mock_migrate, mock_kb_conn, mock_settings
):
    mock_settings.return_value = MagicMock(
        kb_db_path=":memory:", ra_db_path=":memory:", log_level="WARNING"
    )
    mock_kb_conn.return_value = MagicMock()
    mock_unsynced.return_value = []

    runner = CliRunner()
    result = runner.invoke(cli, ["backfill"])
    assert result.exit_code == 0
    assert "No content to backfill" in result.output
