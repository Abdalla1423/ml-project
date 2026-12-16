"""The authors' pre-trained Do-PFN (``DoPFNRegressor`` in ``Do-PFN/``) as a reference (ms2, R2).

The authors' code loads its weights from the relative path ``artifacts/`` and imports top-level
modules with generic names (``utils``, ``model``, ``scripts``) from the ``Do-PFN/`` folder. This
wrapper hides both: it imports the code from our copy (decision D7) and changes into the folder that
holds ``artifacts/`` only while the authors' code runs. Its ``predict_cate`` overwrites column 0 of
the caller's array in place; this wrapper always passes copies.

The weights (``artifacts/``, ~110 MB) are not in git. Get them with ``bash cluster/hydra.sh
artifacts`` (or by cloning ``Do-PFN`` at the commit in ``docs/third-party.md``) into
``Do-PFN/artifacts/``, or point ``$DOPFN_ARTIFACTS_ROOT`` at the folder that contains ``artifacts/``.
"""

import contextlib
import os
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from dopfn.baselines.simple import _features, _observations

DO_PFN_CODE = Path(__file__).resolve().parents[3] / "Do-PFN"
ARTIFACTS_ROOT_ENV = "DOPFN_ARTIFACTS_ROOT"
ARTIFACT_FILES = ("dopfn_config.pkl", "dopfn_model.pkl", "model_submitit_0ccc_id_171b69db_epoch_-1.cpkt")


def artifacts_root(root: str | Path | None = None) -> Path:
    """Folder that contains ``artifacts/``: ``root``, ``$DOPFN_ARTIFACTS_ROOT`` or ``Do-PFN/``."""
    return Path(root or os.environ.get(ARTIFACTS_ROOT_ENV) or DO_PFN_CODE)


def artifacts_available(root: str | Path | None = None) -> bool:
    """Whether all weight files of the authors' model are present."""
    folder = artifacts_root(root) / "artifacts"
    return all((folder / name).is_file() for name in ARTIFACT_FILES)


def c_compiler_available() -> bool:
    """Whether Triton can build its GPU kernels: it needs ``$CC``, ``gcc`` or ``clang``."""
    return any(shutil.which(cc) for cc in (os.environ.get("CC"), "gcc", "clang") if cc)


def use_pytorch_layer_norm_without_compiler() -> bool:
    """On a GPU the authors' model uses a Triton layer norm (``triton_ln: parameter_free``), which
    fails without a C compiler (our TabPFN container has none). Their module has a PyTorch fallback
    for a missing Triton (``HAS_TRITON = False``: plain ``nn.LayerNorm`` without affine parameters,
    the same computation); switch to it in that case. Call with the authors' code importable.

    Returns:
        Whether the fallback was switched on.
    """
    if c_compiler_available():
        return False
    import model.parameter_free_layer_norm as layer_norm  # the authors' module (Do-PFN/model/)

    layer_norm.HAS_TRITON = False
    return True


@contextlib.contextmanager
def _authors_code(root: Path) -> Iterator[None]:
    """Make the authors' modules importable and run inside the folder holding ``artifacts/``."""
    code = str(DO_PFN_CODE)
    if code not in sys.path:
        sys.path.insert(0, code)
    previous = Path.cwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(previous)


class AuthorsDoPFN(BaseEstimator):
    """The authors' pre-trained Do-PFN with our ``fit`` / ``predict`` / ``predict_cate`` interface.

    ``fit`` only stores the observational data (in-context learning, like our ``Regressor``).
    """

    def __init__(self, root: str | Path | None = None, device: str = "cpu") -> None:
        """Args:
        root: Folder that contains ``artifacts/`` (see ``artifacts_root``).
        device: Inference device; the authors' default is ``"cpu"``.
        """
        self.root = root
        self.device = device

    def fit(self, X_ob: np.ndarray, y_ob: np.ndarray) -> "AuthorsDoPFN":
        """Load the model (once) and give it the observational rows as context."""
        X_ob, y_ob = _observations(X_ob, y_ob)
        root = artifacts_root(self.root)
        if not artifacts_available(root):
            raise FileNotFoundError(
                f"Do-PFN weights not found in {root / 'artifacts'}: run 'bash cluster/hydra.sh artifacts' "
                f"or set ${ARTIFACTS_ROOT_ENV}."
            )
        with _authors_code(root):
            if not hasattr(self, "model_"):
                from scripts.transformer_prediction_interface.base import DoPFNRegressor

                self.model_ = DoPFNRegressor()
                self.model_.device = self.device  # its __init__ takes no arguments
                if self.device != "cpu":
                    use_pytorch_layer_norm_without_compiler()
            self.model_.fit(X_ob.astype(np.float32), y_ob.astype(np.float32))
        self.n_features_in_ = X_ob.shape[1]
        return self

    def _predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted mean outcome at the treatment in column 0 (the authors' code needs a tensor)."""
        with _authors_code(artifacts_root(self.root)):
            prediction = self.model_.predict(torch.tensor(X, dtype=torch.float32))
        return np.asarray(prediction, dtype=float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted interventional outcome under the treatment given in column 0."""
        check_is_fitted(self, "model_")
        return self._predict(_features(X, self.n_features_in_).copy())

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        """Prediction with column 0 set to 1 minus with column 0 set to 0 (on copies of ``X``)."""
        check_is_fitted(self, "model_")
        X = _features(X, self.n_features_in_)
        X_1, X_0 = X.copy(), X.copy()
        X_1[:, 0], X_0[:, 0] = 1, 0
        return self._predict(X_1) - self._predict(X_0)
