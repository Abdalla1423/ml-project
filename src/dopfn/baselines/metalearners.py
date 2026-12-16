"""S- and T-learner (Künzel et al., PNAS 2019) with TabPFN (v2) as base learner (ms2).

The paper's CATE baselines (Do-PFN Appendix D.3.2). The S-learner's outcome predictions are also the
paper's "TabPFN (v2)" baseline for interventional outcomes (Section 4.2): one regressor fitted on the
observational data and queried at the treatment of each query row.

Both learners take any scikit-learn regressor as ``base_learner`` (cloned per fit), so the tests run
without TabPFN; ``None`` means TabPFN (v2), see ``tabpfn_regressor`` and decision D11.
"""

from typing import Any

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from dopfn.baselines.simple import _features, _observations

# Smallest group a T-learner model is fitted on; below this the arm is too small to learn from.
MIN_GROUP_SIZE = 2


def tabpfn_regressor(device: str = "auto", random_state: int = 0, **kwargs: Any) -> Any:
    """Pre-trained TabPFN (v2) regressor with package defaults (decision D11: ``tabpfn==2.0.9``).

    Imported lazily, so the rest of the package works without the optional ``tabpfn`` dependency.

    Args:
        device: ``"auto"`` (CUDA if available), ``"cuda"`` or ``"cpu"``.
        random_state: Seed of TabPFN's ensemble (feature/class shuffling, subsampling).
        kwargs: Further ``TabPFNRegressor`` arguments.
    """
    try:
        from tabpfn import TabPFNRegressor
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            "The S- and T-learner need TabPFN (v2): pip install -e '.[tabpfn]' (see decision D11)."
        ) from error
    return TabPFNRegressor(device=device, random_state=random_state, **kwargs)


def _with_treatment(X: np.ndarray, t: int) -> np.ndarray:
    """Copy of ``X`` with the treatment column set to ``t`` (the caller's array is not changed)."""
    X_t = X.copy()
    X_t[:, 0] = t
    return X_t


class SLearner(BaseEstimator):
    """One regressor on treatment and covariates; CATE = prediction at t=1 minus at t=0."""

    def __init__(self, base_learner: Any | None = None) -> None:
        """Args: base_learner: unfitted sklearn regressor; ``None``: TabPFN (v2)."""
        self.base_learner = base_learner

    def fit(self, X_ob: np.ndarray, y_ob: np.ndarray) -> "SLearner":
        """Fit the regressor on the observational rows (treatment in column 0 as a feature)."""
        X_ob, y_ob = _observations(X_ob, y_ob)
        base = tabpfn_regressor() if self.base_learner is None else self.base_learner
        self.model_ = clone(base).fit(X_ob, y_ob)
        self.n_features_in_ = X_ob.shape[1]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted outcome at the treatment given in column 0 of each row."""
        check_is_fitted(self, "model_")
        return np.asarray(self.model_.predict(_features(X, self.n_features_in_)), dtype=float)

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        """Prediction with column 0 set to 1 minus prediction with column 0 set to 0."""
        check_is_fitted(self, "model_")
        X = _features(X, self.n_features_in_)
        return self.predict(_with_treatment(X, 1)) - self.predict(_with_treatment(X, 0))


class TLearner(BaseEstimator):
    """One regressor per treatment arm on the covariates; CATE = difference of the two."""

    def __init__(self, base_learner: Any | None = None) -> None:
        """Args: base_learner: unfitted sklearn regressor; ``None``: TabPFN (v2)."""
        self.base_learner = base_learner

    def fit(self, X_ob: np.ndarray, y_ob: np.ndarray) -> "TLearner":
        """Fit the control model on rows with t=0 and the treated model on rows with t=1.

        An arm with fewer than ``MIN_GROUP_SIZE`` rows (some case-study contexts have a single
        treated or control unit) cannot be regressed on; it is predicted by the mean outcome of its
        rows. ``fallback_arms_`` lists such arms. Empty arms are rejected (both groups are needed).
        """
        X_ob, y_ob = _observations(X_ob, y_ob)
        if X_ob.shape[1] < 2:
            raise ValueError("The T-learner needs at least one covariate besides the treatment.")
        base = tabpfn_regressor() if self.base_learner is None else self.base_learner
        self.models_, self.fallback_arms_ = [], []
        for t in (0, 1):
            arm = X_ob[:, 0] == t
            if arm.sum() < MIN_GROUP_SIZE:
                self.fallback_arms_.append(t)
                value = float(y_ob[arm].mean())
                self.models_.append(DummyRegressor(strategy="constant", constant=value).fit(X_ob[:1, 1:], [value]))
                continue
            self.models_.append(clone(base).fit(X_ob[arm, 1:], y_ob[arm]))
        self.n_features_in_ = X_ob.shape[1]
        return self

    def _arm_predictions(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predictions of the control and the treated model for every row."""
        check_is_fitted(self, "models_")
        covariates = _features(X, self.n_features_in_)[:, 1:]
        return tuple(np.asarray(m.predict(covariates), dtype=float) for m in self.models_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Prediction of the model of each row's treatment arm (column 0)."""
        y0, y1 = self._arm_predictions(X)
        return np.where(np.asarray(X)[:, 0] == 1, y1, y0)

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        """Treated-model prediction minus control-model prediction."""
        y0, y1 = self._arm_predictions(X)
        return y1 - y0
