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
    # Paths to generated YAML files whose `files:` lists are spliced into `files` at load time.
    # See `_expand_files_from`.
    files_from: list[str] = []
    articles: list[ArticleEntry] = []


class SourcesConfig(BaseModel):
    domains: dict[str, DomainConfig]


def _expand_files_from(config: SourcesConfig, base_dir: Path) -> None:
    """Splice each domain's `files_from:` targets into its `files:` list.

    Some corpus entries are produced in bulk by another tool rather than curated by hand — the
    ~220 Reception Perception profiles emitted by `fantasy-data/scripts/fetch_rp.py`, for
    instance. Inlining those would bury a hand-written config under generated text and commit
    one machine's absolute paths to version control. `files_from` keeps `sources.yaml` the
    single record of what the corpus contains while the generated part stays outside it.

    Targets are resolved relative to the config file's own directory, and a missing one raises
    rather than silently ingesting a smaller corpus than the config describes.
    """
    import yaml

    for domain_name, domain in config.domains.items():
        for reference in domain.files_from:
            path = Path(reference)
            if not path.is_absolute():
                path = base_dir / path
            if not path.exists():
                raise FileNotFoundError(f"files_from target for domain '{domain_name}' not found: {path}")

            raw = yaml.safe_load(path.read_text()) or {}
            entries = raw.get("files") or []
            if not isinstance(entries, list):
                raise ValueError(f"files_from target {path} has a `files:` key that is not a list")
            domain.files.extend(FileEntry.model_validate(entry) for entry in entries)


def load_sources_config(config_path: Path) -> SourcesConfig:
    """Load and validate sources.yaml."""
    import yaml

    if not config_path.exists():
        raise FileNotFoundError(f"Sources config not found: {config_path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    config = SourcesConfig.model_validate(raw)
    _expand_files_from(config, config_path.parent)
    return config
