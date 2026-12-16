"""Create the figures, tables and setup sheet of the ms2 report from the cluster results.

Usage:
    python scripts/make_ms2_report.py
    python scripts/make_ms2_report.py --eval-dir outputs/eval/ms2 --train-dir outputs/train \
        --out docs/milestones/ms2/report
    # authors' prior: our runs from ms2-authors, the baselines from ms2 (first folder wins per method),
    # Do/Dont ratios next to our prior, budget and size runs:
    python scripts/make_ms2_report.py --eval-dir outputs/eval/ms2-authors outputs/eval/ms2 \
        --train-dir outputs/train/authors --compare-eval-dir outputs/eval/ms2 \
        --budget "1.1M 100k=outputs/eval/budget-authors-small-100k" --out docs/milestones/ms2/report/authors

Reads the per-dataset scores and predictions of ``scripts/evaluate_ms2.py`` (``--eval-dir``), the
training logs and checkpoints of the Do-PFN / Dont-PFN runs (``--train-dir``) and, for the
best/median/worst figure, the test datasets (``$DOPFN_CASE_STUDY_ROOT``). Writes PNG and PDF figures,
LaTeX and Markdown tables and ``README.md`` (index with captions and key numbers) to ``--out``.

Conventions (ms2 sheet and ms1 feedback, requirements R1-R6 and L1-L3):
- every error is the normalized MSE of the paper, divided by the squared range of the true
  interventional outcomes of the dataset;
- a method's error on a dataset is the mean over its seeds; tables report the median over datasets
  with a 95% bootstrap interval of that median, and the spread over seeds separately;
- numbers are rounded to 2 significant digits;
- significance: paired Wilcoxon signed-rank tests over datasets, Holm-corrected over the datasets of
  one comparison; the same test per training seed gives "holds in k of n seeds"; a difference "holds"
  if p_Holm < 0.01 and at least 80% of the seeds agree (4 of 5; plan.md, "Analysis plan").
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import wilcoxon

from dopfn.experiment import TRAIN_CONFIGS, test_datasets
from dopfn.viz import show

ROOT = Path(__file__).resolve().parents[1]
CASES = ("observed_confounder", "observed_mediator", "confounder_mediator", "backdoor_criterion",
         "frontdoor_criterion", "common_effect", "unobserved_confounder")
# From the graphs stored in the authors' data (decision D13): only Unobserved Confounder hides a confounder.
HIDDEN_CONFOUNDER = ("unobserved_confounder",)
TITLES = {"prior": "Prior (held out)", "prior_authors": "Authors' prior (held out)", "observed_confounder": "Observed Confounder",
          "observed_mediator": "Observed Mediator", "confounder_mediator": "Confounder + Mediator",
          "unobserved_confounder": "Unobserved Confounder", "backdoor_criterion": "Back-Door",
          "frontdoor_criterion": "Front-Door", "common_effect": "Common Effect"}
LABELS = {"do-pfn": "Do-PFN (ours)", "dont-pfn": "Dont-PFN (ours)", "s-learner": "S-learner (TabPFN v2)",
          "t-learner": "T-learner (TabPFN v2)", "group-means": "Group means",
          "do-pfn-authors": "Do-PFN (authors)"}
SHORT = {"do-pfn": "Do-PFN", "dont-pfn": "Dont-PFN", "s-learner": "S-learner", "t-learner": "T-learner",
         "group-means": "Group means", "do-pfn-authors": "Do-PFN (authors)"}
COLORS = {"do-pfn": "#0072B2", "dont-pfn": "#D55E00", "s-learner": "#009E73", "t-learner": "#CC79A7",
          "group-means": "#999999", "do-pfn-authors": "#56B4E9"}
# The S-learner's outcome prediction is the paper's "TabPFN (v2)" baseline (sheet); the T-learner's
# outcome prediction is not a baseline of the paper, so it is left out of the outcome comparison.
OUTCOME_METHODS = ("do-pfn", "dont-pfn", "s-learner", "group-means", "do-pfn-authors")
CATE_METHODS = ("do-pfn", "dont-pfn", "s-learner", "t-learner", "group-means", "do-pfn-authors")
METRIC_NAMES = {"outcome_nmse": "interventional outcome", "cate_nmse": "CATE", "ate_nmse": "ATE"}
N_BOOTSTRAP = 2000


def sig(value: float, digits: int = 2) -> str:
    """Round to ``digits`` significant digits (ms1 feedback: round numbers)."""
    if value is None or not np.isfinite(value):
        return "n/a"
    if abs(value) >= 10 ** (digits - 1):  # 100 -> "100", not "1e+02"
        return f"{float(f'{value:.{digits}g}'):.0f}"
    return f"{value:.{digits}g}" if abs(value) >= 1e-3 or value == 0 else f"{value:.1e}"


def save(fig: plt.Figure, out: Path, name: str) -> None:
    """Save a figure as PNG (300 dpi) and PDF, then close it."""
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{name}.{suffix}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --- Loading -------------------------------------------------------------------------------------


def load_scores(eval_dirs: list[Path]) -> tuple[pd.DataFrame, dict[str, Path]]:
    """All per-dataset scores (one row per method, seed, dataset and test dataset index).

    A method is taken from the first folder that has it, so our runs on one prior can be combined with
    the baselines of another folder. Returns the scores and the folder of each method.
    """
    frames, sources = [], {}
    for eval_dir in eval_dirs:
        for path in sorted((eval_dir / "scores").glob("*.csv")):
            frame = pd.read_csv(path)
            method = frame.method.iloc[0] if len(frame) else None
            if method is None or sources.get(method, eval_dir) != eval_dir:
                continue
            sources[method] = eval_dir
            frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No scores in {[str(d / 'scores') for d in eval_dirs]}; run scripts/evaluate_ms2.py first.")
    return pd.concat(frames, ignore_index=True), sources


def seed_mean(scores: pd.DataFrame) -> pd.DataFrame:
    """Error of each method on each test dataset, averaged over its seeds."""
    keys = ["method", "dataset", "index"]
    return scores.groupby(keys, as_index=False)[["outcome_nmse", "cate_nmse", "ate_nmse", "seconds"]].mean()


def runs(train_dir: Path) -> dict[str, dict]:
    """Do-PFN / Dont-PFN training runs (``<method>-s<seed>``) with their total time and curves."""
    found = {}
    for method in TRAIN_CONFIGS:
        for folder in sorted(train_dir.glob(f"{method}-s*")):
            metrics = folder / "metrics.csv"
            if not metrics.exists() or not folder.name.removeprefix(f"{method}-s").isdigit():
                continue
            rows = list(csv.DictReader(metrics.open()))
            minutes = np.array([float(r["minutes"]) for r in rows])
            # ``minutes`` restarts at 0 in every (resumed) job: add up the segments.
            restarts = np.flatnonzero(np.diff(minutes) < 0)
            total = float(sum(minutes[i] for i in restarts) + minutes[-1])
            found[folder.name] = {"method": method, "seed": int(folder.name.rsplit("-s", 1)[1]),
                                  "rows": rows, "minutes": total, "jobs": len(restarts) + 1,
                                  "steps": int(rows[-1]["step"]), "folder": folder}
    return found


# --- Statistics ----------------------------------------------------------------------------------


def median_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """Median over datasets and a 95% bootstrap interval of the median (datasets resampled)."""
    values = values[np.isfinite(values)]
    if not len(values):
        return (np.nan, np.nan, np.nan)
    medians = np.median(rng.choice(values, size=(N_BOOTSTRAP, len(values))), axis=1)
    low, high = np.quantile(medians, [0.025, 0.975])
    return float(np.median(values)), float(low), float(high)


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (NaN stays NaN)."""
    p = np.asarray(p_values, dtype=float)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    adjusted = np.full_like(p, np.nan)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


def paired_test(per_dataset: pd.DataFrame, metric: str, a: str, b: str, dataset: str,
                rng: np.random.Generator | None = None) -> dict:
    """Wilcoxon signed-rank test of ``a`` vs ``b`` on the same test datasets of ``dataset``.

    Also the share of datasets where ``a`` is better and the median per-dataset ratio a/b with a 95%
    bootstrap interval (if ``rng`` is given).
    """
    empty = {"p": np.nan, "n": 0, "a_better": np.nan, "ratio": np.nan, "ratio_ci": (np.nan, np.nan)}
    table = per_dataset[per_dataset.dataset == dataset].pivot(index="index", columns="method", values=metric)
    if a not in table or b not in table:
        return empty
    pair = table[[a, b]].dropna()
    if not len(pair):
        return empty
    ratios = (pair[a] / pair[b]).replace([np.inf, -np.inf], np.nan).to_numpy()
    ratio, low, high = median_ci(ratios, rng) if rng is not None else (float(np.nanmedian(ratios)), np.nan, np.nan)
    result = {"n": len(pair), "a_better": float((pair[a] < pair[b]).mean()), "ratio": ratio, "ratio_ci": (low, high)}
    if len(pair) < 5 or np.allclose(pair[a], pair[b]):
        return {**result, "p": np.nan}
    return {**result, "p": float(wilcoxon(pair[a], pair[b]).pvalue)}


def per_seed_tables(scores: pd.DataFrame, a: str, b: str) -> dict[int, pd.DataFrame]:
    """Per training seed of ``a``: a frame like ``seed_mean`` with ``a`` from that seed only and ``b``
    from the same seed if ``b`` has it (Do vs. Dont: same prior datasets), else ``b``'s seed mean."""
    keys = ["method", "dataset", "index"]
    metrics = ["outcome_nmse", "cate_nmse", "ate_nmse"]
    b_rows = scores[scores.method == b]
    b_mean = b_rows.groupby(keys, as_index=False)[metrics].mean()
    tables = {}
    for seed in sorted(scores[scores.method == a].seed.unique()):
        a_seed = scores[(scores.method == a) & (scores.seed == seed)][keys + metrics]
        b_seed = b_rows[b_rows.seed == seed][keys + metrics] if seed in set(b_rows.seed) else b_mean
        tables[int(seed)] = pd.concat([a_seed, b_seed], ignore_index=True)
    return tables


def seed_spread(scores: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Per method and dataset: median over datasets for each seed, then mean and std over seeds."""
    per_seed = scores.groupby(["method", "dataset", "seed"])[metric].median().reset_index()
    return per_seed.groupby(["method", "dataset"])[metric].agg(["mean", "std", "count"]).reset_index()


# --- Tables --------------------------------------------------------------------------------------


def results_table(per_dataset: pd.DataFrame, scores: pd.DataFrame, metric: str, methods: tuple[str, ...],
                  datasets: list[str], out: Path, name: str) -> dict:
    """Median [95% CI] per dataset and method, plus seed std; Markdown and LaTeX."""
    rng = np.random.default_rng(0)
    spread = seed_spread(scores, metric).set_index(["method", "dataset"])
    methods = [m for m in methods if m in set(per_dataset.method)]
    cells, numbers = {}, {}
    for dataset in datasets:
        for method in methods:
            values = per_dataset[(per_dataset.method == method) & (per_dataset.dataset == dataset)][metric]
            med, low, high = median_ci(values.to_numpy(), rng)
            seeds = spread.loc[(method, dataset)] if (method, dataset) in spread.index else None
            seed_std = float(seeds["std"]) if seeds is not None and seeds["count"] > 1 else np.nan
            numbers[(dataset, method)] = {"median": med, "ci": (low, high), "seed_std": seed_std,
                                          "n_seeds": int(seeds["count"]) if seeds is not None else 0}
            text = f"{sig(med)} [{sig(low)}, {sig(high)}]"
            if np.isfinite(seed_std):
                text += f" ±{sig(seed_std, 1)}"
            cells[(dataset, method)] = text
    header = ["Dataset", *[SHORT[m] for m in methods]]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    tex = [r"\begin{tabular}{l" + "c" * len(methods) + "}", r"\toprule",
           " & ".join(header) + r" \\", r"\midrule"]
    for dataset in datasets:
        row = [TITLES[dataset], *[cells.get((dataset, m), "") for m in methods]]
        lines.append("| " + " | ".join(row) + " |")
        tex.append(" & ".join(row).replace("±", r"$\pm$") + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")
    (out / f"{name}.tex").write_text("\n".join(tex) + "\n")
    return numbers


def significance_table(per_dataset: pd.DataFrame, scores: pd.DataFrame, comparisons: list[tuple[str, str, str]],
                       datasets: list[str], out: Path, name: str) -> list[dict]:
    """Paired Wilcoxon tests (``metric``, ``a``, ``b``) per dataset, Holm-corrected over the datasets of
    one comparison, with the per-seed check and the verdict of the "holds" rule (plan.md)."""
    rows = significance_rows(per_dataset, scores, comparisons, datasets)
    lines = ["| Error | Comparison (A vs B) | Dataset | n | A better on | ratio A/B [95% CI] | p (Holm) | seeds agree | verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        share = f"{r['a_better']:.0%}" if np.isfinite(r["a_better"]) else "n/a"
        ratio = f"{sig(r['ratio'])} [{sig(r['ratio_ci'][0])}, {sig(r['ratio_ci'][1])}]"
        lines.append(f"| {METRIC_NAMES[r['metric']]} | {SHORT[r['a']]} vs {SHORT[r['b']]} | {TITLES[r['dataset']]}"
                     f" | {r['n']} | {share} | {ratio} | {sig(r['p_holm'])} | {r['seeds_agree']}/{r['n_seeds']}"
                     f" | {r['verdict']} |")
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")
    return rows


def significance_rows(per_dataset: pd.DataFrame, scores: pd.DataFrame, comparisons: list[tuple[str, str, str]],
                      datasets: list[str]) -> list[dict]:
    """The tests of :func:`significance_table`, one dict per comparison and dataset."""
    rng = np.random.default_rng(1)
    rows = []
    for metric, a, b in comparisons:
        block = [{"metric": metric, "a": a, "b": b, "dataset": d, **paired_test(per_dataset, metric, a, b, d, rng)}
                 for d in datasets]
        for row, p_holm in zip(block, holm([r["p"] for r in block]), strict=True):
            row["p_holm"] = p_holm
        seed_tables = per_seed_tables(scores, a, b)
        agree = {r["dataset"]: 0 for r in block}
        for table in seed_tables.values():
            seed_block = [paired_test(table, metric, a, b, d) for d in datasets]
            for row, test, p_holm in zip(block, seed_block, holm([t["p"] for t in seed_block]), strict=True):
                same_side = np.isfinite(row["a_better"]) and (test["a_better"] > 0.5) == (row["a_better"] > 0.5)
                agree[row["dataset"]] += int(bool(p_holm < 0.01) and same_side)
        for row in block:
            row["seeds_agree"], row["n_seeds"] = agree[row["dataset"]], len(seed_tables)
            holds = row["p_holm"] < 0.01 and row["seeds_agree"] >= np.ceil(0.8 * max(1, row["n_seeds"]))
            row["verdict"] = ("n/a" if not np.isfinite(row["p_holm"]) else
                              ("A better" if row["a_better"] > 0.5 else "B better") if holds else "no clear difference")
        rows += block
    return rows


def budget_table(entries: list[tuple[str, Path]], datasets: list[str], out: Path, name: str) -> None:
    """Budget and size runs (seed 0): Do-PFN's median errors and the median Do/Dont ratio per dataset."""
    rng = np.random.default_rng(2)
    lines = ["| Run | Dataset | Do-PFN outcome | Do-PFN CATE | Do/Dont outcome ratio [95% CI] | Do better on | p |",
             "|---|---|---|---|---|---|---|"]
    for label, eval_dir in entries:
        if not (eval_dir / "scores").is_dir():
            lines.append(f"| {label} | (no results in {eval_dir}) | | | | | |")
            continue
        scores, _ = load_scores([eval_dir])
        per_dataset = seed_mean(scores)
        for dataset in [d for d in datasets if d in set(scores.dataset)]:
            do = per_dataset[(per_dataset.method == "do-pfn") & (per_dataset.dataset == dataset)]
            test = paired_test(per_dataset, "outcome_nmse", "do-pfn", "dont-pfn", dataset, rng)
            share = f"{test['a_better']:.0%}" if np.isfinite(test["a_better"]) else "n/a"
            lines.append(f"| {label} | {TITLES[dataset]} | {sig(do.outcome_nmse.median())} | {sig(do.cate_nmse.median())}"
                         f" | {sig(test['ratio'])} [{sig(test['ratio_ci'][0])}, {sig(test['ratio_ci'][1])}]"
                         f" | {share} | {sig(test['p'])} |")
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")


def cost_table(scores: pd.DataFrame, trained: dict[str, dict], sources: dict[str, Path], out: Path) -> dict:
    """Training time per model and inference time per test dataset per method."""
    devices = {}
    for method, eval_dir in sources.items():
        for path in (eval_dir / "scores").glob(f"{method}-s*.json"):
            if path.stem.rsplit("-s", 1)[0] == method:
                devices[method] = json.loads(path.read_text()).get("gpu") or "CPU"
    lines = ["| Method | Training | Inference per dataset (median) | Hardware |", "|---|---|---|---|"]
    cost = {}
    for method in CATE_METHODS:
        if method not in set(scores.method):
            continue
        seconds = float(scores[scores.method == method].seconds.median())
        minutes = [r["minutes"] for r in trained.values() if r["method"] == method]
        training = f"{sig(np.mean(minutes))} min per run ({len(minutes)} runs)" if minutes else (
            "none (pre-trained by the authors)" if method == "do-pfn-authors" else
            "none (pre-trained TabPFN)" if method in ("s-learner", "t-learner") else "none")
        cost[method] = {"inference_seconds": seconds, "training_minutes": float(np.mean(minutes)) if minutes else None}
        lines.append(f"| {SHORT[method]} | {training} | {sig(seconds)} s | {devices.get(method, 'n/a')} |")
    (out / "tab_cost.md").write_text("\n".join(lines) + "\n")
    return cost


# --- Figures -------------------------------------------------------------------------------------


def boxplots(per_dataset: pd.DataFrame, metric: str, methods: tuple[str, ...], datasets: list[str],
             out: Path, name: str, title: str) -> None:
    """One panel per dataset, one box per method (log scale; seed-averaged error per test dataset)."""
    methods = [m for m in methods if m in set(per_dataset.method)]
    columns = 4
    rows = (len(datasets) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 2.9 * rows), squeeze=False,
                             layout="constrained")
    for ax, dataset in zip(axes.flat, datasets):
        data = [per_dataset[(per_dataset.method == m) & (per_dataset.dataset == dataset)][metric].dropna()
                .clip(lower=1e-8).to_numpy() for m in methods]
        parts = ax.boxplot(data, patch_artist=True, widths=0.65, showfliers=True,
                           flierprops={"markersize": 2, "alpha": 0.5}, medianprops={"color": "black"})
        for patch, method in zip(parts["boxes"], methods):
            patch.set(facecolor=COLORS[method], alpha=0.8)
        hidden = " (hidden confounder)" if dataset in HIDDEN_CONFOUNDER else ""
        ax.set(yscale="log", title=TITLES[dataset] + hidden, xticks=[])
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(datasets):]:
        ax.axis("off")
    fig.supylabel(f"normalized MSE ({METRIC_NAMES[metric]})", fontsize=10)  # once, not per row
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m], alpha=0.8) for m in methods]
    fig.legend(handles, [LABELS[m] for m in methods], loc="outside lower center", ncols=len(methods),
               frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=11)
    save(fig, out, name)


def plot_seed_spread(scores: pd.DataFrame, datasets: list[str], out: Path) -> None:
    """Median outcome error over datasets for each training seed: Do-PFN vs Dont-PFN."""
    per_seed = scores.groupby(["method", "dataset", "seed"]).outcome_nmse.median().reset_index()
    fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    for offset, method in ((-0.12, "do-pfn"), (0.12, "dont-pfn")):
        for i, dataset in enumerate(datasets):
            values = per_seed[(per_seed.method == method) & (per_seed.dataset == dataset)].outcome_nmse
            ax.scatter(np.full(len(values), i + offset), values, color=COLORS[method], s=14,
                       label=LABELS[method] if i == 0 else None)
    ax.set(yscale="log", xticks=range(len(datasets)), ylabel="median normalized MSE\n(outcome), one dot per seed")
    ax.set_xticklabels([TITLES[d] for d in datasets], rotation=20, ha="right", fontsize=8)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, out, "fig_seed_spread")


def plot_training(trained: dict[str, dict], out: Path) -> None:
    """Validation NLL of every Do-PFN and Dont-PFN run (each on its own target)."""
    fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
    for name, run in sorted(trained.items()):
        val = [(int(r["step"]), float(r["val_nll"])) for r in run["rows"] if r["val_nll"]]
        if val:
            steps, nll = zip(*val, strict=True)
            ax.plot(steps, nll, color=COLORS[run["method"]], linewidth=0.9, alpha=0.8,
                    label=LABELS[run["method"]] if run["seed"] == min(
                        r["seed"] for r in trained.values() if r["method"] == run["method"]) else None)
    ax.set(xlabel="training step", ylabel="validation NLL (own target)", title="Pre-training, all seeds")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, out, "fig_training")


def load_predictions(eval_dir: Path, method: str, seed: int, dataset: str) -> list[np.ndarray]:
    """Predicted interventional outcomes per test dataset, as stored by evaluate_ms2.py."""
    data = np.load(eval_dir / "predictions" / f"{method}-s{seed}" / f"{dataset}.npz")
    return np.split(data["y_in"], np.cumsum(data["lengths"])[:-1])


def plot_cases(per_dataset: pd.DataFrame, scores: pd.DataFrame, sources: dict[str, Path], out: Path,
               method: str = "do-pfn", seed: int = 0) -> list[dict]:
    """Best, median and worst case-study dataset of our model by its seed-mean CATE error, with the
    predicted outcomes of training seed ``seed``."""
    own = per_dataset[(per_dataset.method == method) & per_dataset.dataset.isin(CASES)]
    own = own.dropna(subset=["cate_nmse"]).sort_values("cate_nmse").reset_index(drop=True)
    if own.empty or method not in sources:
        return []
    picks = {"best": own.iloc[0], "median": own.iloc[len(own) // 2], "worst": own.iloc[-1]}
    samples, overlays, names, info = [], [], [], []
    for label, row in picks.items():
        dataset, index = row.dataset, int(row["index"])
        sample = list(test_datasets(dataset, n_datasets=index + 1))[index]
        samples.append(sample)
        overlays.append(load_predictions(sources[method], method, seed, dataset)[index])
        names.append(f"{label}: {TITLES[dataset]} #{index} (CATE NMSE {sig(row.cate_nmse)})")
        info.append({"case": label, "dataset": dataset, "index": index, "cate_nmse": float(row.cate_nmse),
                     "outcome_nmse": float(row.outcome_nmse), "n_ob": len(sample.y_ob),
                     "treated_share": float(sample.X_ob[:, 0].float().mean())})
    fig = show(samples, predictions=overlays, names=names)
    save(fig, out, "fig_cases")
    return info


def plot_prior_ratio(per_dataset: pd.DataFrame, other: pd.DataFrame, labels: tuple[str, str], out: Path) -> None:
    """Median per-dataset ratio Do-PFN / Dont-PFN (outcome error) per case study, for two priors."""
    rng = np.random.default_rng(3)
    cases = [c for c in CASES if c in set(per_dataset.dataset) and c in set(other.dataset)]
    fig, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
    # Colours of the priors, not of the methods (the method colours would suggest Do vs. Dont).
    for offset, frame, label, color in ((-0.12, per_dataset, labels[0], "#000000"),
                                        (0.12, other, labels[1], "#999999")):
        tests = [paired_test(frame, "outcome_nmse", "do-pfn", "dont-pfn", c, rng) for c in cases]
        x = np.arange(len(cases)) + offset
        ratio = np.array([t["ratio"] for t in tests])
        low, high = (np.array([t["ratio_ci"][i] for t in tests]) for i in (0, 1))
        ax.errorbar(x, ratio, yerr=[ratio - low, high - ratio], fmt="o", color=color, capsize=3, label=label)
    ax.axhline(1, color="black", linewidth=0.8)
    ax.set(yscale="log", xticks=range(len(cases)),
           ylabel="Do-PFN / Dont-PFN\n(outcome error, median ratio)")
    ax.set_xticklabels([TITLES[c] for c in cases], rotation=20, ha="right", fontsize=8)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, out, "fig_prior_ratio")


def prior_overview(entries: list[tuple[str, Path]], out: Path) -> list[str]:
    """Do-PFN vs. Dont-PFN per case study on several priors (the prior tests, plan.md): one ratio figure
    (``fig_prior_overview``) and the verdicts of the "holds" rule (``tab_prior_overview.md``).

    ``entries`` are (label, eval folder with Do-PFN and Dont-PFN scores); folders without scores are
    listed as missing. Returns one key-number line per prior.
    """
    found = []
    for label, eval_dir in entries:
        if (eval_dir / "scores").is_dir() and list((eval_dir / "scores").glob("dont-pfn-s*.csv")):
            scores = load_scores([eval_dir])[0]
            scores = scores[scores.method.isin(["do-pfn", "dont-pfn"])]
            found.append((label, scores, seed_mean(scores)))
    if not found:
        return []
    cases = [c for c in CASES if all(c in set(per.dataset) for _, _, per in found)]
    rng = np.random.default_rng(4)
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    # Grey levels of the priors (ordered as given), not the method colours.
    greys = np.linspace(0.0, 0.7, len(found))
    width = 0.6 / max(1, len(found) - 1)
    for i, ((label, _, per), grey) in enumerate(zip(found, greys, strict=True)):
        tests = [paired_test(per, "outcome_nmse", "do-pfn", "dont-pfn", c, rng) for c in cases]
        x = np.arange(len(cases)) - 0.3 + i * width
        ratio = np.array([t["ratio"] for t in tests])
        low, high = (np.array([t["ratio_ci"][k] for t in tests]) for k in (0, 1))
        ax.errorbar(x, ratio, yerr=[ratio - low, high - ratio], fmt="osD^v"[i % 5], color=str(grey),
                    capsize=2, markersize=4, label=label)
    ax.axhline(1, color="black", linewidth=0.8)
    ax.set(yscale="log", xticks=range(len(cases)), ylabel="Do-PFN / Dont-PFN\n(outcome error, median ratio)")
    ax.set_xticklabels([TITLES[c] for c in cases], rotation=20, ha="right", fontsize=8)
    ax.legend(frameon=False, fontsize=7, ncol=min(3, len(found)))
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, out, "fig_prior_overview")

    word = {"A better": "Do", "B better": "Dont", "no clear difference": "-", "n/a": "n/a"}
    lines, key = [], []
    for metric in ("outcome_nmse", "cate_nmse"):
        verdicts = {label: {r["dataset"]: r for r in significance_rows(per, scores, [(metric, "do-pfn", "dont-pfn")], cases)}
                    for label, scores, per in found}
        lines += [f"**{METRIC_NAMES[metric]}**: better model by the 'holds' rule (median ratio Do/Dont)", "",
                  "| Case study | " + " | ".join(label for label, _, _ in found) + " |",
                  "|---|" + "---|" * len(found)]
        for case in cases:
            cells = [f"{word[v[case]['verdict']]} ({sig(v[case]['ratio'])})" for v in verdicts.values()]
            lines.append(f"| {TITLES[case]} | " + " | ".join(cells) + " |")
        counts = []
        for label, v in verdicts.items():
            n = {w: sum(word[r["verdict"]] == w for r in v.values()) for w in ("Do", "-", "Dont")}
            counts.append(f"{n['Do']} / {n['-']} / {n['Dont']}")
            if metric == "outcome_nmse":
                key.append(f"prior overview, {label}: Do better / no clear difference / Dont better on "
                           f"{n['Do']} / {n['-']} / {n['Dont']} case studies (outcome)")
        lines += ["| Do / - / Dont | " + " | ".join(counts) + " |", ""]
    missing = [label for label, d in entries if label not in {f[0] for f in found}]
    if missing:
        lines.append("Not yet available: " + ", ".join(missing))
    (out / "tab_prior_overview.md").write_text("\n".join(lines) + "\n")
    return key


# --- Setup sheet (requirement L1: numbers in the report come from here, not typed by hand) -------


def setup_sheet(trained: dict[str, dict], config: dict, scores: pd.DataFrame, out: Path) -> dict:
    """Model, prior, training and evaluation facts taken from configs, checkpoints and logs."""
    sheet: dict = {"runs": {}}
    for name, run in sorted(trained.items()):
        checkpoint = run["folder"] / "checkpoint_best.pt"
        entry = {"steps": run["steps"], "minutes": round(run["minutes"], 1), "jobs": run["jobs"]}
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            entry["parameters"] = int(sum(v.numel() for k, v in state["model"].items() if "borders" not in k))
            entry["git_commit"] = state.get("git_commit")
            train_config = state.get("train_config") or {}
            entry["target"] = train_config.get("target")
            entry["seed"] = train_config.get("seed")
            sheet.setdefault("model_config", state["model_config"])
            sheet.setdefault("train_config", {k: v for k, v in train_config.items() if k != "prior"})
            sheet.setdefault("prior_config", train_config.get("prior"))
        sheet["runs"][name] = entry
    sheet["evaluation"] = {
        "datasets": {d: int(scores[(scores.dataset == d)].groupby(["method", "seed"]).size().max())
                     for d in config["datasets"] if d in set(scores.dataset)},
        "seeds": {m: sorted(int(s) for s in scores[scores.method == m].seed.unique()) for m in sorted(set(scores.method))},
    }
    (out / "setup.json").write_text(json.dumps(sheet, indent=2, default=str) + "\n")
    return sheet


# --- Index ---------------------------------------------------------------------------------------


def write_index(out: Path, figures: dict[str, str], tables: dict[str, str], key_numbers: list[str]) -> None:
    """README.md with captions and the key numbers, so the report text can be checked against them."""
    lines = ["# Material for the ms2 report", "",
             "Created by `python scripts/make_ms2_report.py` from the cluster results. Do not edit by hand.",
             "Errors: normalized MSE (divided by the squared range of the true interventional outcomes).",
             "Per test dataset the error is averaged over the seeds of a method; tables give the median",
             "over datasets with a 95% bootstrap interval of the median, and ± the std over seeds of the",
             "per-seed medians. All numbers rounded to 2 significant digits.", "",
             "## Key numbers", "", *[f"- {line}" for line in key_numbers], "",
             "## Figures", "", "| File | Suggested caption |", "|---|---|",
             *[f"| `{name}` | {caption} |" for name, caption in figures.items()], "",
             "## Tables", "", "| File | Content |", "|---|---|",
             *[f"| `{name}` | {caption} |" for name, caption in tables.items()], ""]
    (out / "README.md").write_text("\n".join(lines))


def main() -> None:
    """Create all ms2 report material."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/eval/ms2.yaml")
    parser.add_argument("--eval-dir", type=Path, nargs="+", default=[Path("outputs/eval/ms2")],
                        help="Result folders; a method is taken from the first folder that has it.")
    parser.add_argument("--compare-eval-dir", type=Path, default=None,
                        help="Do/Dont results on the other prior, for the ratio figure (fig_prior_ratio).")
    parser.add_argument("--labels", nargs=2, default=["this prior", "other prior"],
                        help="Legend labels of --eval-dir and --compare-eval-dir in fig_prior_ratio.")
    parser.add_argument("--prior-overview", action="append", default=[], metavar="LABEL=DIR",
                        help="Do/Dont results of one prior for fig/tab_prior_overview (repeat, in plot order).")
    parser.add_argument("--budget", action="append", default=[], metavar="LABEL=DIR",
                        help="Budget or size run (seed 0) for tab_budget, e.g. '1.1M 100k=outputs/eval/budget-ours-small-100k'.")
    parser.add_argument("--cost-eval-dir", type=Path, default=None,
                        help="Timing run of all methods on one GPU (configs/eval/timing_gpu.yaml) for tab_cost.")
    parser.add_argument("--train-dir", type=Path, default=Path("outputs/train"))
    parser.add_argument("--out", type=Path, default=ROOT / "docs/milestones/ms2/report")
    parser.add_argument("--no-cases", action="store_true", help="Skip the best/median/worst figure (needs the data).")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text())

    scores, sources = load_scores(args.eval_dir)
    per_dataset = seed_mean(scores)
    # Test sets of our model only (the baselines' folder may hold the other prior's test set too).
    available = set(scores[scores.method == "do-pfn"].dataset) or set(scores.dataset)
    datasets = [d for d in ("prior", "prior_authors", *CASES) if d in available]
    cases = [d for d in CASES if d in available]
    trained = runs(args.train_dir)

    boxplots(per_dataset, "outcome_nmse", ("do-pfn", "dont-pfn"), datasets, args.out, "fig_do_vs_dont",
             "Interventional outcomes: Do-PFN vs. Dont-PFN")
    boxplots(per_dataset, "outcome_nmse", OUTCOME_METHODS, datasets, args.out, "fig_outcome_all",
             "Interventional outcomes: all methods")
    boxplots(per_dataset, "cate_nmse", CATE_METHODS, datasets, args.out, "fig_cate",
             "CATE: all methods")
    plot_seed_spread(scores, datasets, args.out)
    if trained:
        plot_training(trained, args.out)
    cases_info = [] if args.no_cases else plot_cases(per_dataset, scores, sources, args.out)
    if args.compare_eval_dir:
        plot_prior_ratio(per_dataset, seed_mean(load_scores([args.compare_eval_dir])[0]), tuple(args.labels), args.out)
    overview_key = prior_overview([(e.split("=", 1)[0], Path(e.split("=", 1)[1])) for e in args.prior_overview],
                                  args.out) if args.prior_overview else []
    if args.budget:
        budget_table([(entry.split("=", 1)[0], Path(entry.split("=", 1)[1])) for entry in args.budget],
                     ["prior", "prior_authors", *CASES],
                     args.out, "tab_budget")

    outcome = results_table(per_dataset, scores, "outcome_nmse", OUTCOME_METHODS, datasets, args.out, "tab_outcome")
    results_table(per_dataset, scores, "cate_nmse", CATE_METHODS, datasets, args.out, "tab_cate")
    results_table(per_dataset, scores, "ate_nmse", CATE_METHODS, datasets, args.out, "tab_ate")
    tests = significance_table(per_dataset, scores, [
        ("outcome_nmse", "do-pfn", "dont-pfn"), ("outcome_nmse", "do-pfn", "s-learner"),
        ("cate_nmse", "do-pfn", "dont-pfn"), ("cate_nmse", "do-pfn", "s-learner"),
        ("cate_nmse", "do-pfn", "t-learner"),
    ], datasets, args.out, "tab_significance")
    cost_scores, cost_sources = load_scores([args.cost_eval_dir]) if args.cost_eval_dir else (scores, sources)
    cost_table(cost_scores, trained, cost_sources, args.out)
    sheet = setup_sheet(trained, config, scores, args.out)

    key = []
    for dataset in datasets:
        do, dont = outcome.get((dataset, "do-pfn")), outcome.get((dataset, "dont-pfn"))
        if do and dont:
            test = next((t for t in tests if t["metric"] == "outcome_nmse" and t["b"] == "dont-pfn"
                         and t["dataset"] == dataset), {})
            key.append(f"{TITLES[dataset]}: outcome NMSE Do-PFN {sig(do['median'])} vs Dont-PFN {sig(dont['median'])}"
                       f" (Do-PFN better on {test.get('a_better', np.nan):.0%} of datasets, p_Holm {sig(test.get('p_holm'))})")
    for info in cases_info:
        key.append(f"{info['case']} case: {TITLES[info['dataset']]} #{info['index']}, CATE NMSE {sig(info['cate_nmse'])},"
                   f" {info['n_ob']} context rows, {info['treated_share']:.0%} treated")
    key += overview_key
    for name, run in sorted(sheet["runs"].items()):
        key.append(f"run {name}: {run['steps']} steps, {run['minutes']} min in {run['jobs']} job(s)")
    write_index(args.out, {
        "fig_do_vs_dont": "Normalized MSE of the predicted interventional outcomes per test dataset (log scale), "
                          "Do-PFN vs. Dont-PFN, per case study and on held-out prior data (R3).",
        "fig_outcome_all": "The same for all methods; the S-learner's outcome is the paper's TabPFN (v2) baseline.",
        "fig_cate": "Normalized MSE of the CATE (log scale), all methods; Unobserved Confounder is the only case "
                    "study with a hidden confounder (R4, D13).",
        "fig_seed_spread": "Median outcome error of each training seed (R5).",
        "fig_training": "Validation NLL of all Do-PFN and Dont-PFN runs, each on its own training target.",
        "fig_prior_ratio": "Median per-dataset ratio of the outcome errors Do-PFN / Dont-PFN with 95% interval, "
                           "per case study, on both priors (below 1: Do-PFN better).",
        "fig_prior_overview": "Median per-dataset ratio Do-PFN / Dont-PFN (outcome error) with 95% interval per "
                              "case study, for our prior, the prior tests and the authors' prior (below 1: Do-PFN better).",
        "fig_cases": "Best, median and worst case-study dataset of Do-PFN (seed-mean CATE error), with the seed-0 "
                     "predicted interventional outcomes (R6).",
    }, {
        "tab_outcome.md/.tex": "Outcome NMSE: median [95% CI] ± seed std (R1, R3).",
        "tab_cate.md/.tex": "CATE NMSE, same format (R4).",
        "tab_ate.md/.tex": "ATE NMSE, same format.",
        "tab_significance.md": "Paired Wilcoxon tests over datasets, Holm-corrected per comparison; ratio A/B, "
                               "seeds agreeing and the verdict of the 'holds' rule (R5, G3).",
        "tab_prior_overview.md": "Do-PFN vs. Dont-PFN per case study and prior: verdict of the 'holds' rule and "
                                 "median ratio, outcome and CATE; counts Do / no clear difference / Dont.",
        "tab_budget.md": "Budget and size runs (seed 0): Do-PFN errors and Do/Dont ratio (Methodology).",
        "tab_cost.md": "Training and inference cost (discussion).",
        "setup.json": "Setup numbers from configs, checkpoints and logs (L1).",
    }, key)
    print(f"Report material in {args.out}")
    print("\n".join(key))


if __name__ == "__main__":
    main()
