"""dopfn: replication and extension of Do-PFN (Robertson et al., NeurIPS 2025)."""

from typing import Any

__version__ = "0.1.0"
__all__ = ["train_apply"]


def __getattr__(name: str) -> Any:
    """``dopfn.train_apply`` (ms2 sheet), imported on first use so ``import dopfn`` stays light."""
    if name == "train_apply":
        from dopfn.experiment import train_apply

        return train_apply
    raise AttributeError(f"module 'dopfn' has no attribute {name!r}")
