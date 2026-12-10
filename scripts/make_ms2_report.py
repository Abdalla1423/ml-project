"""Create the figures, tables and setup sheet of the ms2 report from the cluster results.

Usage:
    python scripts/make_ms2_report.py
    python scripts/make_ms2_report.py --eval-dir outputs/eval/ms2 --train-dir outputs/train \
        --out docs/milestones/ms2/report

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
- significance: paired Wilcoxon signed-rank tests over datasets, Holm-corrected per table.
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
    return f"{value:.{digits}g}" if abs(value) >= 1e-3 or value == 0 else f"{value:.1e}"


def save(fig: plt.Figure, out: Path, name: str) -> None:
    """Save a figure as PNG (300 dpi) and PDF, then close it."""
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{name}.{suffix}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --- Loading -------------------------------------------------------------------------------------


def load_scores(eval_dir: Path) -> pd.DataFrame:
    """All per-dataset scores (one row per method, seed, dataset and test dataset index)."""
    frames = [pd.read_csv(path) for path in sorted((eval_dir / "scores").glob("*.csv"))]
    if not frames:
        raise FileNotFoundError(f"No scores in {eval_dir / 'scores'}; run scripts/evaluate_ms2.py first.")
    return pd.concat(frames, ignore_index=True)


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


def paired_test(per_dataset: pd.DataFrame, metric: str, a: str, b: str, dataset: str) -> dict:
    """Wilcoxon signed-rank test of ``a`` vs ``b`` on the same test datasets of ``dataset``."""
    table = per_dataset[per_dataset.dataset == dataset].pivot(index="index", columns="method", values=metric)
    if a not in table or b not in table:
        return {"p": np.nan, "n": 0, "a_better": np.nan}
    pair = table[[a, b]].dropna()
    if len(pair) < 5 or np.allclose(pair[a], pair[b]):
        return {"p": np.nan, "n": len(pair), "a_better": float((pair[a] < pair[b]).mean()) if len(pair) else np.nan}
    return {"p": float(wilcoxon(pair[a], pair[b]).pvalue), "n": len(pair),
            "a_better": float((pair[a] < pair[b]).mean())}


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


def significance_table(per_dataset: pd.DataFrame, comparisons: list[tuple[str, str, str]],
                       datasets: list[str], out: Path, name: str) -> list[dict]:
    """Paired Wilcoxon tests (``metric``, ``a``, ``b``) per dataset, Holm-corrected over the table."""
    rows = []
    for metric, a, b in comparisons:
        for dataset in datasets:
            rows.append({"metric": metric, "a": a, "b": b, "dataset": dataset,
                         **paired_test(per_dataset, metric, a, b, dataset)})
    for row, p_holm in zip(rows, holm([r["p"] for r in rows]), strict=True):
        row["p_holm"] = p_holm
    lines = ["| Error | Comparison | Dataset | n | A better on | p (Holm) |", "|---|---|---|---|---|---|"]
    for r in rows:
        share = f"{r['a_better']:.0%}" if np.isfinite(r["a_better"]) else "n/a"
        lines.append(f"| {METRIC_NAMES[r['metric']]} | {SHORT[r['a']]} vs {SHORT[r['b']]} | {TITLES[r['dataset']]}"
                     f" | {r['n']} | {share} | {sig(r['p_holm'])} |")
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")
    return rows


def cost_table(scores: pd.DataFrame, trained: dict[str, dict], eval_dir: Path, out: Path) -> dict:
    """Training time per model and inference time per test dataset per method."""
    devices = {}
    for path in (eval_dir / "scores").glob("*.json"):
        devices[path.stem.rsplit("-s", 1)[0]] = json.loads(path.read_text()).get("gpu") or "CPU"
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
    for ax in axes[:, 0]:
        ax.set_ylabel(f"normalized MSE ({METRIC_NAMES[metric]})")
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


def plot_cases(scores: pd.DataFrame, eval_dir: Path, out: Path, method: str = "do-pfn", seed: int = 0) -> list[dict]:
    """Best, median and worst case-study dataset of our model (by CATE error), with its predictions."""
    own = scores[(scores.method == method) & (scores.seed == seed) & scores.dataset.isin(CASES)]
    own = own.dropna(subset=["cate_nmse"]).sort_values("cate_nmse").reset_index(drop=True)
    if own.empty:
        return []
    picks = {"best": own.iloc[0], "median": own.iloc[len(own) // 2], "worst": own.iloc[-1]}
    samples, overlays, names, info = [], [], [], []
    for label, row in picks.items():
        dataset, index = row.dataset, int(row["index"])
        sample = list(test_datasets(dataset, n_datasets=index + 1))[index]
        samples.append(sample)
        overlays.append(load_predictions(eval_dir, method, seed, dataset)[index])
        names.append(f"{label}: {TITLES[dataset]} #{index} (CATE NMSE {sig(row.cate_nmse)})")
        info.append({"case": label, "dataset": dataset, "index": index, "cate_nmse": float(row.cate_nmse),
                     "outcome_nmse": float(row.outcome_nmse), "n_ob": int(row.n_ob),
                     "treated_share": float(sample.X_ob[:, 0].float().mean())})
    fig = show(samples, predictions=overlays, names=names)
    save(fig, out, "fig_cases")
    return info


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
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/eval/ms2"))
    parser.add_argument("--train-dir", type=Path, default=Path("outputs/train"))
    parser.add_argument("--out", type=Path, default=ROOT / "docs/milestones/ms2/report")
    parser.add_argument("--no-cases", action="store_true", help="Skip the best/median/worst figure (needs the data).")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text())

    scores = load_scores(args.eval_dir)
    per_dataset = seed_mean(scores)
    available = set(scores.dataset)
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
    cases_info = [] if args.no_cases else plot_cases(scores, args.eval_dir, args.out)

    outcome = results_table(per_dataset, scores, "outcome_nmse", OUTCOME_METHODS, datasets, args.out, "tab_outcome")
    results_table(per_dataset, scores, "cate_nmse", CATE_METHODS, datasets, args.out, "tab_cate")
    results_table(per_dataset, scores, "ate_nmse", CATE_METHODS, datasets, args.out, "tab_ate")
    tests = significance_table(per_dataset, [
        ("outcome_nmse", "do-pfn", "dont-pfn"), ("outcome_nmse", "do-pfn", "s-learner"),
        ("cate_nmse", "do-pfn", "dont-pfn"), ("cate_nmse", "do-pfn", "s-learner"),
        ("cate_nmse", "do-pfn", "t-learner"),
    ], datasets, args.out, "tab_significance")
    cost_table(scores, trained, args.eval_dir, args.out)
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
        "fig_cases": "Best, median and worst case-study dataset of Do-PFN (seed 0) by CATE error, with its "
                     "predicted interventional outcomes (R6).",
    }, {
        "tab_outcome.md/.tex": "Outcome NMSE: median [95% CI] ± seed std (R1, R3).",
        "tab_cate.md/.tex": "CATE NMSE, same format (R4).",
        "tab_ate.md/.tex": "ATE NMSE, same format.",
        "tab_significance.md": "Paired Wilcoxon tests over datasets, Holm-corrected (R5).",
        "tab_cost.md": "Training and inference cost (discussion).",
        "setup.json": "Setup numbers from configs, checkpoints and logs (L1).",
    }, key)
    print(f"Report material in {args.out}")
    print("\n".join(key))


if __name__ == "__main__":
    main()
