"""Choose between our prior and the authors' prior (decision D14) from a prior config.

A prior config YAML selects the source with a top-level key ``source``: ``ours`` (default,
``dopfn.data.prior``) or ``authors`` (``dopfn.data.authors_prior``).
"""

from pathlib import Path

from dopfn.common.config import load_yaml
from dopfn.data.authors_prior import AuthorsPriorConfig, AuthorsPriorSampler
from dopfn.data.prior import PriorConfig, PriorSampler

AnyPriorConfig = PriorConfig | AuthorsPriorConfig
SOURCES = ("ours", "authors")


def load_any_prior_config(path: str | Path) -> AnyPriorConfig:
    """Load a prior config YAML of either source.

    Raises:
        ValueError: Unknown source or unknown keys.
    """
    raw = load_yaml(path)
    source = raw.pop("source", "ours")
    if source not in SOURCES:
        raise ValueError(f"Unknown prior source {source!r} in {path}. Choose one of {SOURCES}.")
    return AuthorsPriorConfig.from_dict(raw) if source == "authors" else PriorConfig.from_dict(raw)


def make_prior_sampler(config: AnyPriorConfig | None = None) -> PriorSampler | AuthorsPriorSampler:
    """Sampler for ``config`` (``None``: our prior with default settings)."""
    if isinstance(config, AuthorsPriorConfig):
        return AuthorsPriorSampler(config)
    return PriorSampler(config)


def prior_source(config: AnyPriorConfig | None) -> str:
    """``'authors'`` or ``'ours'``."""
    return "authors" if isinstance(config, AuthorsPriorConfig) else "ours"
