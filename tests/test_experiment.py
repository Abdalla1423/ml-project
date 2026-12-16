"""Tests for dopfn.experiment.train_apply (shared, ms2). IDs refer to docs/milestones/ms2/requirements.md."""

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import dopfn
from dopfn.data import CASE_STUDIES
from dopfn.experiment import METHODS, apply, checkpoint_path, make_estimator, test_datasets, train_apply

# A tiny training config (no prior file: PriorConfig defaults), so a test can train in seconds.
TINY_TRAIN = {
    "seed": 0,
    "device": "cpu",
    "model": {"n_bins": 20, "d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 32},
    "train": {
        "steps": 4, "batch_size": 2, "n_train_min": 10, "n_train_max": 30, "n_test": 8, "warmup_steps": 2,
        "val_every": 2, "n_val_datasets": 4, "val_batch_size": 2, "n_border_datasets": 10, "log_every": 2,
        "checkpoint_every": 2, "target": "interventional",
    },
}


def _tiny_config(tmp_path: Path, target: str = "interventional") -> Path:
    config = {**TINY_TRAIN, "train": {**TINY_TRAIN["train"], "target": target}}
    path = tmp_path / f"tiny_{target}.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def _check_aligned(predictions: list, n_datasets: int) -> None:
    samples = list(test_datasets("prior", n_datasets))
    assert len(predictions) == len(samples) == n_datasets
    for prediction, sample in zip(predictions, samples):
        n_query = len(sample.y_in)
        assert prediction.y_in.shape == prediction.cate.shape == (n_query,)
        assert np.isfinite(prediction.y_in).all() and np.isfinite(prediction.cate).all()


def test_train_apply_signature() -> None:  # req I1
    params = inspect.signature(train_apply).parameters
    assert list(params)[:2] == ["method", "dataset"]
    assert params["method"].default == "do-pfn" and params["dataset"].default == "observed_confounder"
    assert all(p.default is not inspect.Parameter.empty for p in params.values())
    assert dopfn.train_apply is train_apply


def test_methods_cover_the_sheet() -> None:  # req I5
    assert {"do-pfn", "dont-pfn", "s-learner", "t-learner"} <= set(METHODS)


def test_group_means_on_prior_test_data() -> None:  # req I2, I4
    _check_aligned(train_apply("group-means", "prior", n_datasets=3), 3)


@pytest.mark.parametrize(("method", "target"), [("do-pfn", "interventional"), ("dont-pfn", "observational")])
def test_trains_when_no_checkpoint_then_reuses_it(tmp_path: Path, method: str, target: str) -> None:  # req I3, I5
    config = _tiny_config(tmp_path, target)
    first = train_apply(method, "prior", checkpoint_dir=tmp_path, train_config=config, device="cpu", n_datasets=2)
    path = checkpoint_path(method, 0, tmp_path)
    assert path.is_file()
    stamp = path.stat().st_mtime_ns
    second = train_apply(method, "prior", checkpoint_dir=tmp_path, device="cpu", n_datasets=2)
    assert path.stat().st_mtime_ns == stamp  # loaded, not retrained
    for a, b in zip(first, second):
        np.testing.assert_allclose(a.cate, b.cate, rtol=1e-5, atol=1e-6)
    _check_aligned(second, 2)


def test_missing_checkpoint_without_training_raises(tmp_path: Path) -> None:  # req I3
    with pytest.raises(FileNotFoundError):
        train_apply("dont-pfn", "prior", checkpoint_dir=tmp_path, train_if_missing=False, n_datasets=1)


def test_unknown_method_raises() -> None:
    with pytest.raises(ValueError):
        train_apply("x-learner", "prior", n_datasets=1)


@pytest.mark.parametrize("method", ["s-learner", "t-learner"])
def test_tabpfn_learners(method: str, monkeypatch: pytest.MonkeyPatch) -> None:  # req I5; needs TabPFN
    pytest.importorskip("tabpfn")
    # TabPFN refuses > 1000 context rows on a CPU (slow); the real runs use a GPU.
    monkeypatch.setenv("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")
    _check_aligned(train_apply(method, "prior", n_datasets=2, device="cpu"), 2)


def test_every_case_study_has_test_data() -> None:  # req I2; needs the converted case studies
    try:
        for name in CASE_STUDIES:
            sample = next(iter(test_datasets(name, n_datasets=1)))
            assert sample.X_in.shape[0] == sample.y_in.shape[0] > 0
    except FileNotFoundError:
        pytest.skip("case studies not available locally ($DOPFN_CASE_STUDY_ROOT)")


def test_no_estimate_when_the_context_has_one_treatment_group() -> None:  # R2 (authors' prior test set)
    sample = next(test_datasets("prior", n_datasets=1))
    one_group = sample._replace(X_ob=sample.X_ob.clone().index_fill_(1, torch.tensor([0]), 1.0))
    (_, prediction, _), = apply(make_estimator("group-means"), [one_group])
    assert np.isnan(prediction.y_in).all() and np.isnan(prediction.cate).all()
    assert len(prediction.cate) == len(sample.y_in)
