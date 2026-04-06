from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from knowledge_base.sources import (
    ArticleEntry,
    ChannelEntry,
    DomainConfig,
    FileEntry,
    SourcesConfig,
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


def test_load_real_config():
    """Load the actual config/sources.yaml in the repo."""
    config_path = Path(__file__).parent.parent / "config" / "sources.yaml"
    if config_path.exists():
        config = load_sources_config(config_path)
        assert "fantasy_football" in config.domains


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
    data = {
        "domains": {
            "test": {
                "channels": [{"name": "X", "url": "https://youtube.com/@x"}]
            }
        }
    }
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
