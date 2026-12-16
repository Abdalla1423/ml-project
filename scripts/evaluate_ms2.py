"""ms2 evaluation: per-dataset errors of every method and seed on the prior and the case studies.

Usage:
    python scripts/evaluate_ms2.py --config configs/eval/ms2.yaml
    python scripts/evaluate_ms2.py --methods s-learner t-learner --device cuda

For each method and seed it writes ``<out_dir>/scores/<method>-s<seed>.csv`` (one row per test
dataset: normalized outcome, CATE and ATE error, the outcome range used, sizes and the wall time of
fit + predict) and ``<out_dir>/predictions/<method>-s<seed>/<dataset>.npz``. Finished
(method, seed, dataset) combinations are skipped, so a job that hit its time limit can be rerun.
Do-PFN / Dont-PFN runs without a checkpoint or with unfinished training are skipped.
"""

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import torch
import yaml

from dopfn.evaluation import dataset_scores
from dopfn.experiment import METHODS, TRAIN_CONFIGS, apply, checkpoint_path, make_estimator, test_datasets

FIELDS = ("method", "seed", "dataset", "index", "outcome_nmse", "cate_nmse", "ate_nmse", "range",
          "n_ob", "n_query", "seconds")


def done_datasets(path: Path) -> set[str]:
    """Datasets already in a scores CSV (each dataset is written in one go when it is finished)."""
    if not path.exists():
        return set()
    with path.open() as f:
        return {row["dataset"] for row in csv.DictReader(f)}


def training_finished(checkpoint: Path) -> bool:
    """Whether the run of ``checkpoint`` reached its configured number of steps."""
    latest = checkpoint.parent / "checkpoint_latest.pt"
    if not latest.is_file():
        return True  # a checkpoint given without its run folder: trust it
    state = torch.load(latest, map_location="cpu", weights_only=True)
    return state["step"] >= (state.get("train_config") or {}).get("steps", 0)


def run_method(method: str, seed: int, config: dict, out_dir: Path, device: str) -> None:
    """Evaluate one method and seed on all configured datasets that are not done yet."""
    name = f"{method}-s{seed}"
    scores_path = out_dir / "scores" / f"{name}.csv"
    todo = [d for d in config["datasets"] if d not in done_datasets(scores_path)]
    if not todo:
        print(f"{name}: done")
        return
    if method in TRAIN_CONFIGS:
        checkpoint = checkpoint_path(method, seed, config["checkpoint_dir"])
        if not checkpoint.is_file():
            print(f"{name}: no checkpoint in {config['checkpoint_dir']}, skipped")
            return
        if not training_finished(checkpoint):
            print(f"{name}: training not finished (continue it with hydra.sh train), skipped")
            return
    estimator = make_estimator(method, seed, checkpoint_dir=config["checkpoint_dir"],
                               train_if_missing=False, device=device)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "scores" / f"{name}.json").write_text(json.dumps({
        "host": platform.node(), "device": device,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }) + "\n")
    for dataset in todo:
        n = config["n_prior_datasets"] if dataset.startswith("prior") else config.get("n_case_study_datasets")
        rows, predictions = [], {"y_in": [], "cate": []}
        for index, (sample, prediction, seconds) in enumerate(apply(estimator, test_datasets(dataset, n))):
            if np.isfinite(prediction.y_in).all() and np.isfinite(prediction.cate).all():
                scores = dataset_scores(sample.y_in.numpy(), sample.cate.numpy(), prediction.y_in, prediction.cate)
            else:  # no estimate (one treatment group in the context, see ``apply``)
                scores = {"outcome_nmse": np.nan, "cate_nmse": np.nan, "ate_nmse": np.nan,
                          "range": float(np.ptp(sample.y_in.numpy()))}
            rows.append({"method": method, "seed": seed, "dataset": dataset, "index": index, **scores,
                         "n_ob": len(sample.y_ob), "n_query": len(sample.y_in), "seconds": seconds})
            predictions["y_in"].append(prediction.y_in)
            predictions["cate"].append(prediction.cate)
        prediction_path = out_dir / "predictions" / name / f"{dataset}.npz"
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(prediction_path, y_in=np.concatenate(predictions["y_in"]),
                            cate=np.concatenate(predictions["cate"]),
                            lengths=np.array([len(p) for p in predictions["y_in"]]))
        new_file = not scores_path.exists()
        with scores_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerows(rows)
        median = np.nanmedian([r["cate_nmse"] for r in rows])
        print(f"{name} {dataset}: {len(rows)} datasets, median CATE NMSE {median:.3g}, "
              f"{sum(r['seconds'] for r in rows):.0f} s", flush=True)


def main() -> None:
    """Evaluate the configured (or the given) methods."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/eval/ms2.yaml")
    parser.add_argument("--methods", nargs="+", choices=METHODS, help="Only these methods.")
    parser.add_argument("--device", default="auto", help="auto, cuda or cpu.")
    parser.add_argument("--out-dir", type=Path, help="Override the config's out_dir.")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(args.out_dir or config["out_dir"])
    for method, seeds in config["methods"].items():
        if args.methods and method not in args.methods:
            continue
        for seed in seeds:
            run_method(method, int(seed), config, out_dir, args.device)


if __name__ == "__main__":
    main()
