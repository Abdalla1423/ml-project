"""``train_apply`` from the ms2 sheet: load data, train a method (or load it), predict on test data.

Shared module (decision D10): it ties together data, model, training and baselines.

Methods:
    ``do-pfn``, ``dont-pfn``: our models (``configs/train/do_pfn.yaml`` / ``dont_pfn.yaml``, same
        architecture, prior and budget; only the training target differs). A stored checkpoint
        ``<checkpoint_dir>/<method>-s<seed>/checkpoint_best.pt`` is used if it exists (the run names
        of ``cluster/hydra.sh train --name <method>-s<seed> --seed <seed>``); otherwise the model is
        trained into that folder first.
    ``s-learner``, ``t-learner``: TabPFN (v2) as base learner (decision D11); ``seed`` is TabPFN's
        random state. The S-learner's outcome predictions are the paper's "TabPFN (v2)" baseline.
    ``group-means``: difference of group means (ms1).
    ``do-pfn-authors``: the authors' pre-trained Do-PFN (``DoPFNRegressor``) as a reference.
"""

import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np

from dopfn.data import CausalDataset, load_data

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_CONFIGS: dict[str, Path] = {
    "do-pfn": REPO_ROOT / "configs/train/do_pfn.yaml",
    "dont-pfn": REPO_ROOT / "configs/train/dont_pfn.yaml",
}
BASELINES = ("s-learner", "t-learner", "group-means", "do-pfn-authors")
METHODS: tuple[str, ...] = (*TRAIN_CONFIGS, *BASELINES)
DEFAULT_CHECKPOINT_DIR = Path("outputs/train")

# Held-out prior test set: its own seed stream (training uses seed 0.., validation its own stream,
# decision D6) and the size used in ms1 (configs/eval/default.yaml).
PRIOR_TEST_SEED = 1000
N_PRIOR_TEST_DATASETS = 256


class Prediction(NamedTuple):
    """Predictions for the query rows of one test dataset, aligned with its ``X_in`` rows.

    Attributes:
        y_in: Predicted interventional outcome under the treatment given in column 0 of ``X_in``.
        cate: Predicted CATE of each query row.
    """

    y_in: np.ndarray
    cate: np.ndarray


def checkpoint_path(method: str, seed: int = 0, checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR) -> Path:
    """Where the checkpoint of ``method`` trained with ``seed`` is stored (and looked up)."""
    return Path(checkpoint_dir) / f"{method}-s{seed}" / "checkpoint_best.pt"


def test_datasets(
    dataset: str = "observed_confounder", n_datasets: int | None = None, data_root: str | Path | None = None
) -> Iterator[CausalDataset]:
    """The test data of ``dataset``: all datasets of a case study, or a held-out prior test set
    (``'prior'``: ours, ``'prior_authors'``: the authors' prior, D14)."""
    if dataset in ("prior", "prior_authors"):
        return load_data(dataset, seed=PRIOR_TEST_SEED, n_datasets=n_datasets or N_PRIOR_TEST_DATASETS)
    return load_data(dataset, n_datasets=n_datasets, data_root=data_root)


test_datasets.__test__ = False  # not a pytest test, despite the name


def make_estimator(
    method: str = "do-pfn",
    seed: int = 0,
    checkpoint: str | Path | None = None,
    checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
    train_if_missing: bool = True,
    train_config: str | Path | None = None,
    device: str = "auto",
):
    """Build the fitted-on-demand estimator of ``method`` (``fit`` / ``predict`` / ``predict_cate``).

    Args: see ``train_apply``.
    """
    if method in TRAIN_CONFIGS:
        from dopfn.model import Model, Regressor
        from dopfn.training import load_train_config, train
        from dopfn.training.loop import load_checkpoint, resolve_device

        path = Path(checkpoint) if checkpoint is not None else checkpoint_path(method, seed, checkpoint_dir)
        if not path.is_file():
            if checkpoint is not None or not train_if_missing:
                raise FileNotFoundError(f"No checkpoint for {method} (seed {seed}) at {path}.")
            model_config, config = load_train_config(
                train_config or TRAIN_CONFIGS[method], seed=seed, out_dir=str(path.parent), device=device
            )
            train(Model.from_config(model_config), config, resume=True)
        return Regressor(load_checkpoint(path), device=resolve_device(device))
    if method in ("s-learner", "t-learner"):
        from dopfn.baselines import SLearner, TLearner, tabpfn_regressor

        learner = SLearner if method == "s-learner" else TLearner
        return learner(tabpfn_regressor(device=device, random_state=seed))
    if method == "group-means":
        from dopfn.baselines import GroupMeanDifference

        return GroupMeanDifference()
    if method == "do-pfn-authors":
        from dopfn.baselines import AuthorsDoPFN

        return AuthorsDoPFN(device="cpu" if device == "auto" else device)
    raise ValueError(f"Unknown method {method!r}. Choose one of {list(METHODS)}.")


def train_apply(
    method: str = "do-pfn",
    dataset: str = "observed_confounder",
    seed: int = 0,
    checkpoint: str | Path | None = None,
    checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
    train_if_missing: bool = True,
    train_config: str | Path | None = None,
    device: str = "auto",
    n_datasets: int | None = None,
    data_root: str | Path | None = None,
) -> list[Prediction]:
    """Train (or load) ``method`` and predict interventional outcomes and CATEs on ``dataset``.

    Args:
        method: One of ``METHODS`` (see the module docstring).
        dataset: ``'prior'`` / ``'prior_authors'`` (held-out test set of our / the authors' prior) or a
            case-study name (``dopfn.data.CASE_STUDIES``).
        seed: Training seed of ``do-pfn`` / ``dont-pfn``; random state of TabPFN for the learners.
        checkpoint: Explicit checkpoint for ``do-pfn`` / ``dont-pfn`` (must exist).
        checkpoint_dir: Folder with one run folder ``<method>-s<seed>`` per trained model.
        train_if_missing: Train ``do-pfn`` / ``dont-pfn`` if no checkpoint is found (else raise).
        train_config: Training config to use instead of the method's default (e.g. for a quick test).
            For a fair comparison, Do-PFN and Dont-PFN must use configs that differ only in the target.
        device: ``"auto"``, ``"cuda"`` or ``"cpu"``.
        n_datasets: Use only the first ``n_datasets`` test datasets (``None``: all; prior: 256).
        data_root: Root of the converted case studies (default ``$DOPFN_CASE_STUDY_ROOT``).

    Returns:
        One ``Prediction`` per test dataset, in the order ``test_datasets`` yields them.
    """
    estimator = make_estimator(method, seed, checkpoint, checkpoint_dir, train_if_missing, train_config, device)
    return [prediction for _, prediction, _ in apply(estimator, test_datasets(dataset, n_datasets, data_root))]


def apply(estimator, samples: Iterable[CausalDataset]) -> Iterator[tuple[CausalDataset, Prediction, float]]:
    """Fit ``estimator`` on each dataset's observational rows and predict its query rows.

    A method that cannot fit a context with only one treatment group (the observational baselines;
    rare, e.g. 1 of 256 test datasets of the authors' prior) gets an all-NaN prediction there: no
    estimate, and paired comparisons leave that dataset out.

    Yields:
        ``(sample, prediction, seconds)``; ``seconds`` is the wall time of fit + predict + predict_cate.
    """
    for sample in samples:
        start = time.perf_counter()
        X_ob, X_in = sample.X_ob.numpy(), sample.X_in.numpy()
        try:
            estimator.fit(X_ob, sample.y_ob.numpy())
            prediction = Prediction(
                np.asarray(estimator.predict(X_in), dtype=float),
                np.asarray(estimator.predict_cate(X_in), dtype=float),
            )
        except ValueError:
            if np.unique(X_ob[:, 0]).size == 2:
                raise
            prediction = Prediction(np.full(len(X_in), np.nan), np.full(len(X_in), np.nan))
        yield sample, prediction, time.perf_counter() - start

