"""Statistics of scripts/make_ms2_report.py (ms2 R5, G3; the "holds" rule of ms2/plan.md)."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd

REPORT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/make_ms2_report.py"), run_name="report")


def _scores(method: str, seeds: list[int], factor: float, n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)  # same base errors for every method
    base = rng.uniform(0.01, 0.1, n)
    rows = [{"method": method, "seed": s, "dataset": "observed_confounder", "index": i,
             "outcome_nmse": base[i] * factor * (1 + 0.01 * s), "cate_nmse": base[i], "ate_nmse": base[i],
             "seconds": 0.1} for s in seeds for i in range(n)]
    return pd.DataFrame(rows)


def _write(folder: Path, frame: pd.DataFrame, name: str) -> None:
    (folder / "scores").mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / "scores" / f"{name}.csv", index=False)


def test_first_folder_wins_per_method(tmp_path: Path) -> None:
    _write(tmp_path / "a", _scores("do-pfn", [0], 1.0), "do-pfn-s0")
    _write(tmp_path / "b", _scores("do-pfn", [0], 9.0), "do-pfn-s0")
    _write(tmp_path / "b", _scores("s-learner", [0], 2.0), "s-learner-s0")
    scores, sources = REPORT["load_scores"]([tmp_path / "a", tmp_path / "b"])
    assert sources == {"do-pfn": tmp_path / "a", "s-learner": tmp_path / "b"}
    assert len(scores[scores.method == "do-pfn"]) == 40


def test_holds_rule(tmp_path: Path) -> None:
    # Do-PFN half the error of Dont-PFN on every dataset and seed: holds in 5 of 5 seeds.
    scores = pd.concat([_scores("do-pfn", list(range(5)), 0.5), _scores("dont-pfn", list(range(5)), 1.0)])
    rows = REPORT["significance_table"](REPORT["seed_mean"](scores), scores, [("outcome_nmse", "do-pfn", "dont-pfn")],
                                       ["observed_confounder"], tmp_path, "tab")
    (row,) = rows
    assert row["verdict"] == "A better" and row["seeds_agree"] == row["n_seeds"] == 5
    assert abs(row["ratio"] - 0.5) < 0.02 and row["ratio_ci"][0] <= row["ratio"] <= row["ratio_ci"][1]
    # Identical errors: no clear difference.
    same = pd.concat([_scores("do-pfn", [0], 1.0), _scores("dont-pfn", [0], 1.0)])
    (row,) = REPORT["significance_table"](REPORT["seed_mean"](same), same, [("outcome_nmse", "do-pfn", "dont-pfn")],
                                          ["observed_confounder"], tmp_path, "tab")
    assert row["verdict"] in ("n/a", "no clear difference")


def test_prior_overview_counts_verdicts_per_prior(tmp_path: Path) -> None:
    # Prior "a": Do-PFN half of Dont-PFN's error; prior "b": twice; prior "c": no results yet.
    for name, factor in (("a", 0.5), ("b", 2.0)):
        for method, f in (("do-pfn", factor), ("dont-pfn", 1.0)):
            for seed in range(5):
                _write(tmp_path / name, _scores(method, [seed], f), f"{method}-s{seed}")
    entries = [("a", tmp_path / "a"), ("b", tmp_path / "b"), ("c", tmp_path / "c")]
    key = REPORT["prior_overview"](entries, tmp_path)
    assert key[0].endswith("1 / 0 / 0 case studies (outcome)") and key[1].endswith("0 / 0 / 1 case studies (outcome)")
    table = (tmp_path / "tab_prior_overview.md").read_text()
    assert "| Observed Confounder | Do (0.5) | Dont (2) |" in table and "Not yet available: c" in table
    assert (tmp_path / "fig_prior_overview.png").exists()
