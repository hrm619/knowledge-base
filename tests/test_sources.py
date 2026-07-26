from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from knowledge_base.sources import (
    ArticleEntry,
    load_sources_config,
)


def _write_yaml(tmp_path: Path, data: dict) -> Path:
    f = tmp_path / "sources.yaml"
    with open(f, "w") as fh:
        yaml.dump(data, fh)
    return f


VALID_CONFIG = {
    "domains": {
        "fantasy_football": {
            "season": 2025,
            "default_content_tag": "preview",
            "channels": [
                {
                    "name": "JJ",
                    "url": "https://www.youtube.com/@LateRoundFF",
                    "analyst": "jj",
                    "trust_tier": "core",
                    "cutoff": "2024-12-01",
                }
            ],
            "files": [
                {
                    "path": "data/articles/test.pdf",
                    "analyst": "barrett",
                    "trust_tier": "core",
                    "title": "Test Article",
                    "published_at": "2025-07-15",
                }
            ],
        }
    }
}


def test_load_valid_config(tmp_path):
    f = _write_yaml(tmp_path, VALID_CONFIG)
    config = load_sources_config(f)
    assert "fantasy_football" in config.domains
    domain = config.domains["fantasy_football"]
    assert domain.season == 2025
    assert len(domain.channels) == 1
    assert domain.channels[0].analyst == "jj"
    assert len(domain.files) == 1
    assert domain.files[0].title == "Test Article"


REAL_CONFIG = Path(__file__).resolve().parent.parent / "config" / "sources.yaml"


def _uncaptured_files_from(config_path: Path) -> list[str]:
    """The real config's `files_from:` targets that aren't on this machine.

    Resolved from the raw YAML rather than through `load_sources_config`, which is the code
    under test: it raises on a missing target by design, so asking it would conflate "this
    machine hasn't run the capture" with the regression the test exists to catch.
    """
    if not config_path.exists():
        return []
    raw = yaml.safe_load(config_path.read_text()) or {}
    missing = []
    for domain in (raw.get("domains") or {}).values():
        for reference in domain.get("files_from") or []:
            path = Path(reference)
            if not path.is_absolute():
                path = config_path.parent / path
            if not path.exists():
                missing.append(reference)
    return missing


_UNCAPTURED = _uncaptured_files_from(REAL_CONFIG)


@pytest.mark.integration
@pytest.mark.skipif(
    bool(_UNCAPTURED),
    reason=(
        f"config/sources.yaml splices in generated file lists that are not on this machine: {_UNCAPTURED}. "
        "Those are gitignored captures from a paid site, produced by "
        "`fantasy-data/scripts/fetch_rp.py --profiles`, so CI can never have them. Nothing is broken — "
        "run the capture to exercise this test locally."
    ),
)
def test_load_real_config():
    """Load the actual config/sources.yaml in the repo, splices and all."""
    config = load_sources_config(REAL_CONFIG)
    assert "fantasy_football" in config.domains
    # The domain declares `files: []`, so every entry here arrived via `files_from` — this is
    # the only test that proves the real config's splice targets still parse.
    assert config.domains["fantasy_football"].files


def test_invalid_trust_tier(tmp_path):
    data = {
        "domains": {
            "test": {
                "channels": [
                    {
                        "name": "X",
                        "url": "https://youtube.com/@x",
                        "analyst": "x",
                        "trust_tier": "invalid",
                        "cutoff": "2024-01-01",
                    }
                ]
            }
        }
    }
    f = _write_yaml(tmp_path, data)
    with pytest.raises(ValidationError, match="trust_tier"):
        load_sources_config(f)


def test_invalid_cutoff_format(tmp_path):
    data = {
        "domains": {
            "test": {
                "channels": [
                    {
                        "name": "X",
                        "url": "https://youtube.com/@x",
                        "analyst": "x",
                        "trust_tier": "core",
                        "cutoff": "not-a-date",
                    }
                ]
            }
        }
    }
    f = _write_yaml(tmp_path, data)
    with pytest.raises(ValidationError, match="cutoff"):
        load_sources_config(f)


def test_missing_required_channel_fields(tmp_path):
    data = {"domains": {"test": {"channels": [{"name": "X", "url": "https://youtube.com/@x"}]}}}
    f = _write_yaml(tmp_path, data)
    with pytest.raises(ValidationError):
        load_sources_config(f)


def test_empty_channels_and_files_valid(tmp_path):
    data = {"domains": {"test": {"season": 2025, "channels": [], "files": []}}}
    f = _write_yaml(tmp_path, data)
    config = load_sources_config(f)
    assert config.domains["test"].channels == []
    assert config.domains["test"].files == []


def test_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_sources_config(Path("/nonexistent/sources.yaml"))


def test_default_content_tag_defaults(tmp_path):
    data = {"domains": {"test": {"channels": [], "files": []}}}
    f = _write_yaml(tmp_path, data)
    config = load_sources_config(f)
    assert config.domains["test"].default_content_tag == ""
    assert config.domains["test"].season == 0


def test_article_entry_valid():
    entry = ArticleEntry(
        url="https://example.com/article",
        analyst="barrett",
        trust_tier="core",
        title="Test Article",
        published_at="2025-03-15",
    )
    assert entry.url == "https://example.com/article"
    assert entry.cookies == ""


def test_article_entry_invalid_trust_tier():
    with pytest.raises(ValidationError, match="trust_tier"):
        ArticleEntry(
            url="https://example.com/article",
            analyst="test",
            trust_tier="invalid",
        )


def test_domain_config_with_articles(tmp_path):
    data = {
        "domains": {
            "test": {
                "season": 2025,
                "channels": [],
                "files": [],
                "articles": [
                    {
                        "url": "https://example.com/article",
                        "analyst": "barrett",
                        "trust_tier": "core",
                        "title": "Test Article",
                    }
                ],
            }
        }
    }
    f = _write_yaml(tmp_path, data)
    config = load_sources_config(f)
    assert len(config.domains["test"].articles) == 1
    assert config.domains["test"].articles[0].url == "https://example.com/article"


def test_articles_default_empty(tmp_path):
    data = {"domains": {"test": {"channels": [], "files": []}}}
    f = _write_yaml(tmp_path, data)
    config = load_sources_config(f)
    assert config.domains["test"].articles == []


class TestFilesFrom:
    """`files_from:` splices generated file lists into a domain (see _expand_files_from)."""

    def _write_config(self, tmp_path, body):
        cfg = tmp_path / "sources.yaml"
        cfg.write_text(body)
        return cfg

    def test_generated_entries_are_spliced_in(self, tmp_path):
        (tmp_path / "generated.yaml").write_text(
            "files:\n"
            '  - path: "/abs/one.html"\n'
            "    analyst: harmon\n"
            "    trust_tier: core\n"
            '    title: "One"\n'
            "    season: 2025\n"
            "    content_tag: profile\n"
        )
        cfg = self._write_config(
            tmp_path,
            "domains:\n"
            "  fantasy_football:\n"
            "    files:\n"
            '      - path: "hand.pdf"\n'
            "        analyst: barrett\n"
            "        trust_tier: core\n"
            '        title: "Hand curated"\n'
            "    files_from:\n"
            '      - "generated.yaml"\n',
        )
        config = load_sources_config(cfg)
        files = config.domains["fantasy_football"].files
        assert [f.title for f in files] == ["Hand curated", "One"]
        assert files[1].season == 2025
        assert files[1].content_tag == "profile"

    def test_target_resolved_relative_to_the_config_directory(self, tmp_path):
        nested = tmp_path / "config"
        nested.mkdir()
        (nested / "generated.yaml").write_text(
            'files:\n  - path: "/abs/x.html"\n    analyst: harmon\n    trust_tier: core\n    title: "X"\n'
        )
        cfg = self._write_config_at(nested, 'domains:\n  d:\n    files_from:\n      - "generated.yaml"\n')
        assert len(load_sources_config(cfg).domains["d"].files) == 1

    def _write_config_at(self, directory, body):
        cfg = directory / "sources.yaml"
        cfg.write_text(body)
        return cfg

    def test_missing_target_raises_rather_than_silently_shrinking_the_corpus(self, tmp_path):
        cfg = self._write_config(tmp_path, 'domains:\n  d:\n    files_from:\n      - "nope.yaml"\n')
        with pytest.raises(FileNotFoundError, match="files_from target"):
            load_sources_config(cfg)

    def test_absent_files_from_changes_nothing(self, tmp_path):
        cfg = self._write_config(tmp_path, "domains:\n  d:\n    files: []\n")
        assert load_sources_config(cfg).domains["d"].files == []
