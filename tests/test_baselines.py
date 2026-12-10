"""Numerical checks of the Part C baselines on a known SCM."""

import numpy as np
import pytest
import torch
from sklearn.exceptions import NotFittedError

from dopfn.baselines import GroupMeanDifference, ObservationalRegression
from dopfn.evaluation._synthetic import synthetic_sample


def test_group_means_use_observational_data_and_ignore_covariates() -> None:
    X_ob, y_ob, X_in, _, _, cate = synthetic_sample()
    model = GroupMeanDifference().fit(X_ob, y_ob)
    expected = np.array([y_ob[X_ob[:, 0] == t].mean() for t in (0, 1)])
    np.testing.assert_allclose(model.predict(X_in), expected[X_in[:, 0].astype(int)])
    np.testing.assert_allclose(model.predict_cate(X_in), expected[1] - expected[0])
    assert abs(model.predict_cate(X_in).mean() - cate.mean()) > 1


def test_linear_regression_recovers_heterogeneous_effect_without_mutating_x() -> None:
    X_ob, y_ob, X_in, y_in, _, cate = synthetic_sample()
    model = ObservationalRegression().fit(X_ob, y_ob[:, None])
    original = X_in.copy()
    np.testing.assert_allclose(model.predict(X_in), y_in)
    np.testing.assert_allclose(model.predict_cate(X_in), cate)
    np.testing.assert_array_equal(X_in, original)


@pytest.mark.parametrize("estimator", [GroupMeanDifference, ObservationalRegression])
def test_baseline_requires_fit_and_two_groups(estimator: type) -> None:
    model = estimator()
    with pytest.raises(NotFittedError):
        model.predict(np.array([[0, 1]]))
    with pytest.raises(ValueError, match="both treatment groups"):
        model.fit(np.array([[0, 1], [0, 2]]), np.array([1, 2]))
    with pytest.raises(ValueError, match="binary"):
        model.fit(np.array([[0, 1], [2, 2]]), np.array([1, 2]))


@pytest.mark.parametrize("estimator", [GroupMeanDifference, ObservationalRegression])
def test_treatment_only_data(estimator: type) -> None:
    model = estimator().fit(np.array([[0], [1]]), np.array([5, 9]))
    np.testing.assert_allclose(model.predict(np.array([[1], [0]])), [9, 5])
    np.testing.assert_allclose(model.predict_cate(np.array([[1], [0]])), [4, 4])


# --- ms2: S- and T-learner (requirement IDs refer to docs/milestones/ms2/requirements.md) ---------

from sklearn.linear_model import LinearRegression  # noqa: E402

from dopfn.baselines import SLearner, TLearner  # noqa: E402


def _linear_data(effect, n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Confounded data y = 2x + t * effect(x) + noise, with treatment more likely for large x."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-2 * x))).astype(float)
    y = 2 * x + t * effect(x) + 0.01 * rng.normal(size=n)
    return np.column_stack([t, x]), y


def test_s_learner_recovers_constant_effect_without_mutating_x() -> None:  # req ms2 R2
    X, y = _linear_data(lambda x: 3.0)
    model = SLearner(LinearRegression()).fit(X, y)
    X_query = X[:50].copy()
    np.testing.assert_allclose(model.predict_cate(X_query), 3.0, atol=0.01)
    np.testing.assert_array_equal(X_query, X[:50])
    np.testing.assert_allclose(model.predict(X_query), y[:50], atol=0.05)


def test_t_learner_recovers_heterogeneous_effect() -> None:  # req ms2 R2
    X, y = _linear_data(lambda x: 1 + 2 * x)
    model = TLearner(LinearRegression()).fit(X, y)
    np.testing.assert_allclose(model.predict_cate(X[:50]), 1 + 2 * X[:50, 1], atol=0.01)
    np.testing.assert_allclose(model.predict(X[:50]), y[:50], atol=0.05)


def test_t_learner_predicts_a_tiny_arm_by_its_mean() -> None:  # ms2: case studies with 1 treated unit
    X, y = _linear_data(lambda x: 1.0, n=40)
    X[:, 0] = 0
    X[0, 0] = 1  # a single treated row
    model = TLearner(LinearRegression()).fit(X, y)
    assert model.fallback_arms_ == [1]
    np.testing.assert_allclose(model.predict(X[:1]), y[:1])  # treated arm: its only outcome
    np.testing.assert_allclose(model._arm_predictions(X[:3])[1], np.full(3, y[0]))
    X[0, 0] = 0  # no treated row at all
    with pytest.raises(ValueError):
        TLearner(LinearRegression()).fit(X, y)


@pytest.mark.parametrize("learner", [SLearner, TLearner])
def test_learners_with_tabpfn(learner: type) -> None:  # req ms2 R2, D11; needs TabPFN and its weights
    pytest.importorskip("tabpfn")
    X, y = _linear_data(lambda x: 1 + x, n=100)
    model = learner().fit(X, y)
    cate = model.predict_cate(X[:20])
    assert cate.shape == (20,) and np.isfinite(cate).all()
    assert np.mean((cate - (1 + X[:20, 1])) ** 2) < 0.5


def test_authors_do_pfn_reference() -> None:  # req ms2 R2; needs the authors' weights (Do-PFN/artifacts)
    from dopfn.baselines.reference import AuthorsDoPFN, artifacts_available

    if not artifacts_available():
        pytest.skip("Do-PFN weights not available (bash cluster/hydra.sh artifacts)")
    pytest.importorskip("einops")
    X, y = _linear_data(lambda x: 1 + x, n=150)
    X_query = X[100:].copy()
    model = AuthorsDoPFN().fit(X[:100], y[:100])
    cate, outcome = model.predict_cate(X_query), model.predict(X_query)
    np.testing.assert_array_equal(X_query, X[100:])  # the authors' predict_cate mutates; ours must not
    assert cate.shape == outcome.shape == (50,) and np.isfinite(cate).all()
    assert np.mean((outcome - y[100:]) ** 2) < np.var(y[100:])


def test_authors_layer_norm_falls_back_without_a_c_compiler(monkeypatch: pytest.MonkeyPatch) -> None:  # R2, cost
    from dopfn.baselines import reference

    monkeypatch.syspath_prepend(str(reference.DO_PFN_CODE))
    layer_norm = pytest.importorskip("model.parameter_free_layer_norm")
    monkeypatch.setattr(layer_norm, "HAS_TRITON", True)
    monkeypatch.setattr(reference.shutil, "which", lambda name: None)
    monkeypatch.delenv("CC", raising=False)
    assert reference.use_pytorch_layer_norm_without_compiler() and layer_norm.HAS_TRITON is False
    x = torch.randn(3, 8)
    torch.testing.assert_close(layer_norm.ParameterFreeLayerNormTriton(8)(x),
                               torch.nn.functional.layer_norm(x, (8,)))
    with torch.autocast("cpu", dtype=torch.bfloat16):  # autocast runs layer_norm in float32
        assert layer_norm.ParameterFreeLayerNormTriton(8)(x.bfloat16()).dtype == torch.bfloat16
