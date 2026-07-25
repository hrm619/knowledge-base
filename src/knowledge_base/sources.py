"""Sources config loader — Pydantic models + YAML parsing."""

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, field_validator

VALID_TRUST_TIERS = {"core", "supplementary", "exploratory"}


class ChannelEntry(BaseModel):
    name: str
    url: str
    analyst: str
    trust_tier: str
    cutoff: str
    content_tag: str = ""

    @field_validator("trust_tier")
    @classmethod
    def validate_trust_tier(cls, v: str) -> str:
        if v not in VALID_TRUST_TIERS:
            raise ValueError(f"Invalid trust_tier: {v}. Must be one of {VALID_TRUST_TIERS}")
        return v

    @field_validator("cutoff")
    @classmethod
    def validate_cutoff_format(cls, v: str) -> str:
        try:
            datetime.strptime(v, "%Y-%m-%d")
        except ValueError:
            raise ValueError(f"Invalid cutoff date format: {v}. Expected YYYY-MM-DD")
        return v


class FileEntry(BaseModel):
    path: str
    analyst: str
    trust_tier: str
    title: str
    published_at: str = ""
    content_tag: str = ""
    # Overrides the domain's season. Curated entries spanning several seasons can
    # then share one domain (= one chroma collection) instead of being split into
    # per-season domains, which search cannot cross.
    season: int = 0

    @field_validator("trust_tier")
    @classmethod
    def validate_trust_tier(cls, v: str) -> str:
        if v not in VALID_TRUST_TIERS:
            raise ValueError(f"Invalid trust_tier: {v}. Must be one of {VALID_TRUST_TIERS}")
        return v


class ArticleEntry(BaseModel):
    url: str
    analyst: str
    trust_tier: str
    title: str = ""
    published_at: str = ""
    content_tag: str = ""
    cookies: str = ""
    # See FileEntry.season.
    season: int = 0

    @field_validator("trust_tier")
    @classmethod
    def validate_trust_tier(cls, v: str) -> str:
        if v not in VALID_TRUST_TIERS:
            raise ValueError(f"Invalid trust_tier: {v}. Must be one of {VALID_TRUST_TIERS}")
        return v


class DomainConfig(BaseModel):
    season: int = 0
    default_content_tag: str = ""
    channels: list[ChannelEntry] = []
    files: list[FileEntry] = []
    articles: list[ArticleEntry] = []


class SourcesConfig(BaseModel):
    domains: dict[str, DomainConfig]


def load_sources_config(config_path: Path) -> SourcesConfig:
    """Load and validate sources.yaml."""
    import yaml

    if not config_path.exists():
        raise FileNotFoundError(f"Sources config not found: {config_path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    return SourcesConfig.model_validate(raw)
