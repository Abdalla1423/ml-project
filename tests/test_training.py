"""Tests for dopfn.training (owner: B). Requirement IDs refer to docs/milestones/ms1/requirements.md,
or to ms2 where marked."""

from dataclasses import replace
from pathlib import Path

import math
import pytest
import torch

from dopfn.common.config import load_yaml
from dopfn.data.prior import PriorSampler, derive_seed
from dopfn.model import Model, Regressor, nll_loss, normalize_y, to_model_batch
from dopfn.training import TrainConfig, load_checkpoint, load_train_config, train
from dopfn.training.loop import read_metrics, sample_batch

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL = {"n_bins": 20, "d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 32}


def _config(out_dir: Path, **kwargs) -> TrainConfig:
    base = TrainConfig(
        steps=6, batch_size=2, n_train_min=10, n_train_max=30, n_test=8, warmup_steps=2,
        val_every=3, n_val_datasets=4, val_batch_size=2, n_border_datasets=10, log_every=2,
        checkpoint_every=3, out_dir=str(out_dir), device="cpu",
    )
    return replace(base, **kwargs)


def test_train_config_defaults() -> None:
    assert TrainConfig().steps > 0
    with pytest.raises(ValueError):
        TrainConfig(n_train_min=10, n_train_max=5)


def test_yaml_configs_load() -> None:
    pilots = [f"{p.parent.name}/{p.stem}" for d in ("pilot", "budget", "paper") for p in sorted((REPO_ROOT / "configs/train" / d).glob("*.yaml"))]
    for name in ("default", "debug", "do_pfn", "dont_pfn", "do_pfn_authors", "dont_pfn_authors", *pilots):
        model_config, config = load_train_config(REPO_ROOT / "configs/train" / f"{name}.yaml")
        Model.from_config(model_config)
        assert config.steps > 0 and config.prior.m_max > 0
    _, config = load_train_config(REPO_ROOT / "configs/train/debug.yaml", steps=7, device=None)
    assert config.steps == 7 and config.device == "auto"


def test_ms2_configs_differ_only_in_target() -> None:  # req ms2 I6
    """Do-PFN and Dont-PFN: same architecture, prior and budget; only the training target differs."""
    configs = {}
    for suffix in ("", "_authors"):
        do, dont = (load_yaml(REPO_ROOT / "configs/train" / f"{name}{suffix}.yaml") for name in ("do_pfn", "dont_pfn"))
        assert (do["train"].pop("target"), dont["train"].pop("target")) == ("interventional", "observational")
        do["train"].pop("out_dir"), dont["train"].pop("out_dir")
        assert do == dont
        configs[suffix] = do
    # The two priors' runs differ only in the prior (and the robust bin range it needs).
    assert (configs[""].pop("data"), configs["_authors"].pop("data")) == (
        "configs/data/prior.yaml", "configs/data/prior_authors.yaml")
    assert configs["_authors"]["train"].pop("border_tail_quantile") == 1e-4
    assert configs[""] == configs["_authors"]


def test_threshold_test_configs_differ_only_in_prior_and_target() -> None:  # ms2 prior test (plan.md)
    for name in ("do_pfn", "dont_pfn"):
        base, test = (load_yaml(REPO_ROOT / "configs/train" / f"{name}{suffix}.yaml") for suffix in ("", "_threshold"))
        assert (base.pop("data"), test.pop("data")) == ("configs/data/prior.yaml", "configs/data/prior_threshold.yaml")
        base["train"].pop("out_dir"), test["train"].pop("out_dir")
        assert base == test
        noise = load_yaml(REPO_ROOT / "configs/train" / f"{name}_threshold_noise.yaml")  # second prior test
        assert noise.pop("data") == "configs/data/prior_threshold_noise.yaml"
        noise["train"].pop("out_dir")
        assert noise == test
        only = load_yaml(REPO_ROOT / "configs/train" / f"{name}_noise.yaml")  # third prior test
        assert only.pop("data") == "configs/data/prior_noise.yaml"
        only["train"].pop("out_dir")
        assert only == test


def test_budget_and_paper_dont_pfn_configs_differ_only_in_target() -> None:  # req ms2 I6 (plan.md)
    pairs = [(f"budget/{run}", f"budget/{run}_dont")
             for run in ("ours_small_100k", "authors_small_100k", "ours_large_30k", "authors_large_30k",
                         "authors_large_30k_1000bins", "authors_large_100k_1000bins")]
    for do_name, dont_name in [*pairs, ("paper/do_pfn", "paper/dont_pfn"), ("paper/do_pfn_1000bins", "paper/dont_pfn_1000bins")]:
        do, dont = (load_yaml(REPO_ROOT / f"configs/train/{name}.yaml") for name in (do_name, dont_name))
        assert (do["train"].pop("target"), dont["train"].pop("target")) == ("interventional", "observational")
        do["train"].pop("out_dir"), dont["train"].pop("out_dir")
        assert do == dont


def test_dont_pfn_sees_the_same_data_as_do_pfn() -> None:  # req ms2 I6
    """Same datasets for both models; only the query rows' (treatment, outcome) pair differs.

    Do-PFN: intervention value and outcome under it. Dont-PFN: factual treatment and factual outcome.
    """
    do_config = _config(Path("unused"), target="interventional")
    dont_config = replace(do_config, target="observational")
    for step in range(3):
        do, dont = (sample_batch(PriorSampler(), 0, step, c) for c in (do_config, dont_config))
        n = do.n_ob
        assert torch.equal(torch.nan_to_num(do.X[:, :n]), torch.nan_to_num(dont.X[:, :n]))  # context
        assert torch.equal(torch.nan_to_num(do.X[:, n:, 1:]), torch.nan_to_num(dont.X[:, n:, 1:]))
        assert torch.equal(do.y_ob, dont.y_ob) and do.n_ob == dont.n_ob
    assert not torch.equal(do.X[:, n:, 0], dont.X[:, n:, 0])
    assert not torch.equal(do.y_target, dont.y_target)


def test_batches_are_deterministic() -> None:  # req D6 (seeding)
    config = _config(Path("unused"))
    a, b = (sample_batch(PriorSampler(), 0, 5, config) for _ in range(2))
    assert torch.equal(torch.nan_to_num(a.X), torch.nan_to_num(b.X)) and torch.equal(a.y_target, b.y_target)
    c = sample_batch(PriorSampler(), 0, 6, config)
    assert not torch.equal(a.y_ob, c.y_ob) or a.y_ob.shape != c.y_ob.shape


def test_train_writes_outputs_and_checkpoint_roundtrip(tmp_path: Path) -> None:  # req M7
    torch.manual_seed(0)
    model = Model(**MODEL)
    history = train(model, _config(tmp_path))
    assert history["step"] == [2, 4, 6] and history["val_step"] == [3, 6]
    for name in ("metrics.csv", "loss_curve.png", "checkpoint_latest.pt", "checkpoint_best.pt"):
        assert (tmp_path / name).exists(), name
    rows = read_metrics(tmp_path)
    assert any("val_nll" in r and "val_cate_mse_group_means" in r for r in rows)

    loaded = load_checkpoint(tmp_path / "checkpoint_latest.pt")
    X = torch.randn(1, 15, 3)
    X[..., 0] = torch.randint(0, 2, (1, 15)).float()
    y_ob = torch.randn(1, 10)
    torch.testing.assert_close(loaded(X, y_ob), model.cpu().eval()(X, y_ob))
    reg = Regressor.from_checkpoint(tmp_path / "checkpoint_best.pt")
    assert reg.fit(X[0, :10], y_ob[0]).predict(X[0, 10:]).shape == (5,)


def test_same_seed_same_losses(tmp_path: Path) -> None:
    runs = []
    for name in ("a", "b"):
        torch.manual_seed(123)
        runs.append(train(Model(**MODEL), _config(tmp_path / name)))
    assert runs[0] == runs[1]


def test_resume_continues_the_run(tmp_path: Path) -> None:
    torch.manual_seed(0)
    full = train(Model(**MODEL), _config(tmp_path / "full"))
    torch.manual_seed(0)
    train(Model(**MODEL), _config(tmp_path / "split", steps=6, max_minutes=0.0))  # stops after step 1
    resumed = train(Model(**MODEL), _config(tmp_path / "split"), resume=True)
    assert resumed["step"] == [2, 4, 6]
    for a, b in zip(resumed["val"], full["val"], strict=True):
        assert a == pytest.approx(b, rel=1e-4)


def test_resume_refuses_other_seed_or_target(tmp_path: Path) -> None:  # req ms2 R5 (seeds)
    config = _config(tmp_path, steps=3)
    train(Model(**MODEL), config)
    for change in ({"seed": 1}, {"target": "observational"}):
        with pytest.raises(ValueError, match="different run definition"):
            train(Model(**MODEL), replace(config, steps=6, **change), resume=True)


def test_loss_decreases_on_a_fixed_batch() -> None:  # req M6/M7: the model can fit
    torch.manual_seed(0)
    sampler = PriorSampler()
    batch = to_model_batch([sampler.sample(derive_seed(9, i), n_train=40, n_test=20).data for i in range(4)])
    model = Model(**{**MODEL, "n_bins": 50, "d_model": 32, "n_layers": 2})
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    y = normalize_y(batch.y_target, batch.y_ob)
    losses = []
    for _ in range(60):
        loss = nll_loss(model(batch.X, batch.y_ob), y, model.bar)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 0.5


def test_training_runs_on_the_authors_prior(tmp_path: Path) -> None:  # decision D14
    from dopfn.data.authors_prior import AuthorsPriorConfig

    train(Model(**MODEL), _config(tmp_path, prior=AuthorsPriorConfig()))
    state = torch.load(tmp_path / "checkpoint_latest.pt", map_location="cpu", weights_only=True)
    assert state["train_config"]["prior"]["source"] == "authors"
    _, config = load_train_config(REPO_ROOT / "configs/train/pilot/authors_do.yaml")
    assert isinstance(config.prior, AuthorsPriorConfig)


def test_training_runs_in_mixed_precision(tmp_path: Path) -> None:
    """bf16 autocast with activation checkpointing: training runs, weights stay float32."""
    model = Model(**MODEL)
    history = train(model, _config(tmp_path, mixed_precision=True, activation_checkpointing=True))
    assert all(math.isfinite(v) for v in history["train"] + history["val"])
    assert all(p.dtype == torch.float32 for p in model.parameters())


def test_fixed_row_count_puts_the_rest_into_the_query() -> None:  # paper Algorithm 1 (plan.md, paper recipe)
    config = TrainConfig(n_train_min=10, n_train_max=30, n_rows=40, batch_size=2)
    sizes = set()
    for step in range(5):
        batch = sample_batch(PriorSampler(), 0, step, config)
        assert batch.X.shape[1] == 40 and batch.y_target.shape[1] == 40 - batch.n_ob
        sizes.add(batch.n_ob)
    assert len(sizes) > 1 and all(10 <= n <= 30 for n in sizes)
    with pytest.raises(ValueError):
        TrainConfig(n_train_min=10, n_train_max=40, n_rows=40)


def test_bin_test_configs_differ_only_in_n_bins() -> None:  # ms2 bin test (plan.md)
    for suffix in ("", "_dont"):
        base, test = (load_yaml(REPO_ROOT / f"configs/train/budget/authors_large_30k{bins}{suffix}.yaml")
                      for bins in ("", "_1000bins"))
        assert (base["model"].pop("n_bins"), test["model"].pop("n_bins")) == (100, 1000)
        base["train"].pop("out_dir"), test["train"].pop("out_dir")
        assert base == test
        longer = load_yaml(REPO_ROOT / f"configs/train/budget/authors_large_100k_1000bins{suffix}.yaml")
        assert (longer["model"].pop("n_bins"), longer["train"].pop("steps"), test["train"].pop("steps")) == (1000, 100000, 30000)
        longer["train"].pop("out_dir")
        assert longer == test
    for run in ("do_pfn", "dont_pfn"):  # paper recipe with 1000 bins (plan.md, 2026-12-11)
        base, test = (load_yaml(REPO_ROOT / f"configs/train/paper/{run}{bins}.yaml") for bins in ("", "_1000bins"))
        assert (base["model"].pop("n_bins"), test["model"].pop("n_bins")) == (100, 1000)
        base["train"].pop("out_dir"), test["train"].pop("out_dir")
        assert base == test
