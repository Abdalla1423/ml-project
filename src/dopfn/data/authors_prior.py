"""The authors' Do-PFN prior as a second prior source (decision D14).

Follows ``Do-PFN/priors/doscm.py`` (``get_batch``) step by step and uses the authors' own building
blocks unchanged: the graph generator and SCM builder (``priors/playground_scm/generators.py``), the
structural equations (``MakeStructuralEquations.py``: one linear layer without bias, activation from
{x^2, ReLU, tanh, identity}, additive Gaussian noise) and the threshold binarization of the treatment
(``scm.py``). See ``docs/paper-notes.md``, "The authors' prior vs. ours", for the analysis.

Differences to the released ``get_batch``, each closing a gap or a bug listed in the paper notes:

- One SCM per dataset (their checkpoint config: ``batch_size_per_gp_sample: 1``).
- Hyperparameters per dataset as in their checkpoint config and the paper: 1-6 covariates, 0-4
  hidden nodes (``round(U(0, 4))``), root std ``U(1, 3)``, noise std ``0.3 * Beta(1, 5)`` (paper
  Appendix D.1), Gaussian noise (Appendix E.3), threshold rule ``extreme``.
- Explicit seeds: numpy, ``random`` and torch are seeded per dataset and restored afterwards, so the
  training's random state is untouched. This also removes the ``random.seed(0)`` in
  ``scm.get_next_sample`` repeating the edge draws of the next graph. Node lists are sorted before
  random choices, so results do not depend on Python's hash seed.
- Query rows are units not in the context. Their covariates are the factual values before the
  intervention (paper Algorithm 1 line 14, Appendix C footnote 5; our decision D5); ``y_in`` is
  the outcome under ``do(t_in)`` with the same noise. Both potential outcomes are computed, for the
  ground-truth CATE; the factual treatment and outcome are kept for Dont-PFN.
- Datasets with NaN/inf values or a failed binarization are resampled (``get_batch`` overwrites the
  batch with -100 instead).

Treatment coding as in ``scm.get_zero_one_treatment``: 1 is the lower of the two treatment levels.
"""

import random
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch

from dopfn.data.dataset import CausalDataset
from dopfn.data.prior import PriorSample, derive_seed

DO_PFN_CODE = Path(__file__).resolve().parents[3] / "Do-PFN"
BINARY_STRATEGIES = ("extreme", "mean")


@dataclass
class AuthorsPriorConfig:
    """Hyperparameters of the authors' prior (``configs/data/prior_authors.yaml``).

    Attributes:
        num_features: Range of the number of covariates (inclusive), checkpoint config 1-6.
        num_unobserved: Range for the number of hidden nodes, ``round(U(low, high))``.
        exo_std: Range of the std of the root nodes, ``U(low, high)``.
        noise_scale: Additive noise std is ``noise_scale * Beta(*noise_beta)``.
        noise_beta: Beta parameters of the noise std.
        binary_strategy: Threshold rule of ``scm.set_binarization_params``.
        m_min: Minimum number of observational rows when ``n_train`` is not given (Algorithm 1).
        m_max: Total rows per dataset when sizes are not given.
        min_test: Minimum number of query rows when sizes are sampled.
        max_attempts: Resampling attempts per dataset.
    """

    num_features: tuple[int, int] = (1, 6)
    num_unobserved: tuple[float, float] = (0.0, 4.0)
    exo_std: tuple[float, float] = (1.0, 3.0)
    noise_scale: float = 0.3
    noise_beta: tuple[float, float] = (1.0, 5.0)
    binary_strategy: str = "extreme"
    m_min: int = 10
    m_max: int = 2200
    min_test: int = 10
    max_attempts: int = 100

    def __post_init__(self) -> None:
        for name in ("num_features", "num_unobserved", "exo_std", "noise_beta"):
            value = tuple(getattr(self, name))
            if len(value) != 2 or value[0] > value[1]:
                raise ValueError(f"{name} must be a range (low, high), got {value}")
            setattr(self, name, value)
        if self.num_features[0] < 1 or self.num_unobserved[0] < 0 or self.exo_std[0] <= 0:
            raise ValueError("Need num_features >= 1, num_unobserved >= 0 and exo_std > 0.")
        if self.binary_strategy not in BINARY_STRATEGIES:
            raise ValueError(f"binary_strategy must be one of {BINARY_STRATEGIES}")
        if not 1 <= self.m_min <= self.m_max - self.min_test or self.min_test < 1:
            raise ValueError("Need 1 <= m_min <= m_max - min_test and min_test >= 1.")

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> "AuthorsPriorConfig":
        """Build from the layout of ``configs/data/prior_authors.yaml`` (flat keys).

        Raises:
            ValueError: On unknown keys.
        """
        config = {k: v for k, v in config.items() if k not in ("seed", "source")}
        unknown = set(config) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown authors' prior config keys: {sorted(unknown)}")
        return cls(**config)


@contextmanager
def _seeded(seed: int) -> Iterator[None]:
    """Seed numpy, ``random`` and torch (CPU) for one dataset; restore their states afterwards."""
    np_state, py_state = np.random.get_state(), random.getstate()
    with torch.random.fork_rng(devices=[]):
        np.random.seed(seed % 2**32)
        random.seed(seed)
        torch.manual_seed(seed)
        try:
            yield
        finally:
            np.random.set_state(np_state)
            random.setstate(py_state)


def _authors_modules() -> tuple[Any, Any, Any]:
    """Import the authors' SCM generator, structural equations and noise helper."""
    code = str(DO_PFN_CODE)
    if code not in sys.path:
        # Appended, not prepended: Do-PFN has generic top-level names (utils, datasets, model).
        sys.path.append(code)
    from priors.playground_scm.generators import SCMGenerator
    from priors.playground_scm.MakeStructuralEquations import (
        MakeStructuralEquations,
        make_additive_noise_gaussian,
    )

    return SCMGenerator, MakeStructuralEquations, make_additive_noise_gaussian


def _choice(options: list[str]) -> str:
    """Uniform choice with torch, as ``torch_random_choice`` in the authors' code."""
    return options[int(torch.randperm(len(options))[0])]


class AuthorsPriorSampler:
    """Samples datasets from the authors' prior, one SCM per dataset.

    Args:
        config: Prior config. ``None`` uses the defaults.
    """

    def __init__(self, config: AuthorsPriorConfig | None = None) -> None:
        self.config = config if config is not None else AuthorsPriorConfig()
        self._modules = _authors_modules()

    def _sizes(self, n_train: int | None, n_test: int | None) -> tuple[int, int]:
        """Resolve the numbers of observational and query rows (Algorithm 1, as ``PriorSampler``)."""
        c = self.config
        if n_train is None:
            high = max(c.m_min, c.m_max - (n_test if n_test is not None else c.min_test))
            n_train = int(torch.randint(c.m_min, high + 1, (1,)).item())
        if n_test is None:
            n_test = max(c.m_max - n_train, c.min_test)
        if n_train < 1 or n_test < 1:
            raise ValueError(f"n_train and n_test must be positive, got {n_train}, {n_test}")
        return n_train, n_test

    def sample(self, seed: int, n_train: int | None = None, n_test: int | None = None) -> PriorSample:
        """Sample one dataset. The result is fully determined by the arguments.

        Args:
            seed: Dataset seed (non-negative).
            n_train: Observational rows. ``None``: sampled as in Algorithm 1.
            n_test: Query rows. ``None``: ``m_max - n_train`` (at least ``min_test``).

        Returns:
            The dataset plus the authors' SCM, its graph and the covariate nodes (``t`` first).

        Raises:
            RuntimeError: If no valid dataset is found within ``max_attempts``.
        """
        for attempt in range(self.config.max_attempts):
            with _seeded(derive_seed(seed, attempt)):
                result = self._attempt(n_train, n_test)
            if result is not None:
                data, scm, graph, keys = result
                return PriorSample(data=data, scm=scm, graph=graph, input_vars=keys, seed=seed)
        raise RuntimeError(f"No valid authors' prior dataset for seed {seed} after "
                           f"{self.config.max_attempts} attempts.")

    def _attempt(
        self, n_train: int | None, n_test: int | None
    ) -> tuple[CausalDataset, Any, nx.DiGraph, list[str]] | None:
        """One draw of ``doscm.get_batch`` (see the module docstring); ``None`` if invalid."""
        SCMGenerator, MakeStructuralEquations, make_additive_noise_gaussian = self._modules
        c = self.config
        n_ob, n_in = self._sizes(n_train, n_test)
        n = n_ob + n_in

        # Hyperparameters of this dataset (checkpoint config, paper Appendix D.1).
        num_features = int(np.random.randint(c.num_features[0], c.num_features[1] + 1))
        num_unobserved = int(round(np.random.uniform(*c.num_unobserved)))
        exo_std = float(np.random.uniform(*c.exo_std))
        noise_std = float(c.noise_scale * np.random.beta(*c.noise_beta))
        num_nodes = num_features + num_unobserved + 2  # + treatment + outcome (doscm.py:41)
        edge_prob = float(np.random.uniform(1 / (num_features + 1), 1))  # doscm.py:43-45

        generator = SCMGenerator(
            all_functions={"nonlinear": MakeStructuralEquations},
            seed=int(np.random.randint(0, 10**7)),
            samples_shape=(1, n),
            noise_std=noise_std,
            noise_dist="gaussian",
            nonlins="mixed",
            max_hidden_layers=0,
        )
        graph = generator.create_graph_from_nodes(num_nodes=num_nodes, p=edge_prob)
        scm = generator.create_scm_from_graph(
            graph,
            possible_functions=["nonlinear"],
            exo_distribution=make_additive_noise_gaussian((1, n), exo_std),
            exo_distribution_kwargs={},
        )
        scm.binary_strategy = c.binary_strategy
        scm_graph = scm.create_graph()

        # Treatment: a node with at least one child; outcome: one of its descendants (doscm.py:73-92).
        nodes = list(scm_graph.nodes)
        if scm_graph.number_of_edges() == 0:
            t_key = _choice(nodes)
            y_key = _choice(sorted(set(nodes) - {t_key}))
        else:
            t_key = _choice([v for v in nodes if scm_graph.out_degree(v) > 0])
            y_key = _choice(sorted(nx.descendants(scm_graph, t_key)))
        scm.t_key, scm.y_key = t_key, y_key
        candidates = sorted(set(nodes) - {t_key, y_key})
        covariates = [str(v) for v in np.random.choice(candidates, size=num_features, replace=False)]

        # Observational pass with the binarized treatment (doscm.py:100).
        try:
            endo, exo = scm.get_next_sample(binarize=True, graph=scm_graph)
        except AssertionError:  # scm.set_binarization_params: both levels equal
            return None
        observed = endo | exo
        low, high = float(scm.t1s[0]), float(scm.t2s[0])

        def outcome_under(level: float) -> torch.Tensor:
            """Outcome of every row under do(t = level), same roots and noise (doscm.py:103-115)."""
            value = torch.full((1, n), level)
            roots = dict(exo)
            if t_key in roots:
                roots[t_key] = value
            else:
                scm.do_interventions([(t_key, (lambda: value, {}))])
            endo_do, exo_do = scm.get_next_sample(exogenous_vars=roots, graph=scm_graph)
            scm.undo_interventions()
            return (endo_do | exo_do)[y_key][0]

        y_treated, y_control = outcome_under(low), outcome_under(high)  # code 1 = lower level
        t_code = (observed[t_key][0] < (low + high) / 2).float()  # scm.get_zero_one_treatment
        X = torch.stack([t_code] + [observed[k][0] for k in covariates], dim=1)
        y = observed[y_key][0]

        ctx, qry = slice(0, n_ob), slice(n_ob, n)
        t_in = torch.randint(0, 2, (n_in,)).float()  # doscm.py:105, a fair coin per query row
        X_in = X[qry].clone()
        X_in[:, 0] = t_in
        data = CausalDataset(
            X_ob=X[ctx].float(),
            y_ob=y[ctx].float(),
            X_in=X_in.float(),
            y_in=torch.where(t_in == 1, y_treated[qry], y_control[qry]).float(),
            y_in_ob=y[qry].float(),
            cate=(y_treated[qry] - y_control[qry]).float(),
            t_in_ob=t_code[qry].float(),
        )
        if not all(torch.isfinite(v).all() for v in data):
            return None
        return data, scm, scm_graph, [t_key, *covariates]
