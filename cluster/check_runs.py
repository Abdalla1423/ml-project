"""Health check of our cluster runs (ms2): errors, warning signs and observations.

Run on the Hydra login node from the repo root (standard library only, no container):

    python3 cluster/check_runs.py [--since 2026-12-10T12:00]

Prints only findings it has not printed before (state in outputs/health/state.json), one per line:

- ``ERROR``: a job failed, ran out of memory or hit its time limit; NaN/inf or a traceback in a
  training log; a running job wrote nothing for too long.
- ``WARN``: validation NLL clearly rising; an evaluation that looks broken (median NMSE above
  ``BROKEN_NMSE`` on a dataset, or one seed 3x worse than the other seeds of the same method);
  our job slots idle for more than ``IDLE_MINUTES`` while jobs wait.
- ``NOTE``: finished trainings and evaluations with their headline numbers (also appended to
  outputs/health/notes.log).

The script only detects; fixing stays with the person (or agent) who reads it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

STATE = Path("outputs/health/state.json")
NOTES = Path("outputs/health/notes.log")
BAD_STATES = ("FAILED", "TIMEOUT", "OUT_OF_ME", "NODE_FAIL")
SLOT_LIMITS = {"gpu-teaching-2h": 2, "gpu-teaching-5h": 2, "gpu-teaching-2d": 1}  # 7d: low priority
WAITING_REASONS = ("Priority", "Resources", "None", "Nodes required")
SILENT_MINUTES = {"train": 20, "evaluate": 40}
IDLE_MINUTES = 30
BROKEN_NMSE = 0.5  # NMSE is normalized by the range of y: a median above 0.5 means unusable predictions
SEED_OUTLIER = 3.0
STABLE_MINUTES = 10  # an evaluation file unchanged this long is finished
VAL_RISE = 0.05  # val NLL above the best by more than this (absolute) ...
RISE_CHECKS = 3  # ... at this many validations in a row


def sh(cmd: str) -> str:
    """Run a shell command, return stdout ('' on error)."""
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


def jobs(since: str) -> tuple[list[list[str]], list[list[str]]]:
    """(sacct rows: id, name, state, partition), (squeue rows: id, name, state, partition, reason)."""
    acct = [l.split("|") for l in sh(f"sacct -u $USER -S {since} -X -n -P -o JobID,JobName,State,Partition").splitlines() if l]
    queue = [l.split("|") for l in sh('squeue -u $USER -h -o "%i|%j|%T|%P|%r"').splitlines() if l]
    return acct, queue


def log_of(job_id: str, name: str) -> Path:
    return Path("logs") / f"{name.removeprefix('dopfn-')}-{job_id}.out"


def check_jobs(acct, queue, state) -> list[str]:
    out = []
    for job_id, name, st, part in acct:
        if st.startswith(BAD_STATES):
            tail = " | ".join(l.strip() for l in log_of(job_id, name).read_text(errors="ignore").splitlines()[-3:]) if log_of(job_id, name).exists() else "no log"
            out.append(f"ERROR job {job_id} {name} {st}: {tail[-300:]}")
    now = time.time()
    for job_id, name, st, part, reason in queue:
        if st != "RUNNING":
            continue
        log = log_of(job_id, name)
        if not log.exists():
            continue
        # A pack job (train-pack) writes one log per run: logs/train-<run>-<jobid>.out.
        logs = [log, *sorted(Path("logs").glob(f"train-*-{job_id}.out"))]
        for path in logs:
            text = path.read_text(errors="ignore")
            if "Traceback" in text:
                out.append(f"ERROR job {job_id} {name}: traceback in {path}")
            if any(f"nll {v}" in text for v in ("nan", "inf", "-inf")):
                out.append(f"ERROR job {job_id} {name}: NaN/inf loss in {path}")
        kind = "train" if "train" in name or "pack" in name else "evaluate"
        newest = max(path.stat().st_mtime for path in logs)
        silent = (now - newest) / 60
        if silent > SILENT_MINUTES[kind]:
            last = time.strftime("%H:%M", time.localtime(newest))
            out.append(f"ERROR job {job_id} {name}: no output since {last} (stuck?)")
    # Idle slots: a partition with waiting jobs but fewer running jobs than its limit.
    running = defaultdict(int)
    waiting = defaultdict(int)
    for _, _, st, part, reason in queue:
        if st == "RUNNING":
            running[part] += 1
        elif reason.startswith(WAITING_REASONS):
            waiting[part] += 1
    idle = state.setdefault("idle_since", {})
    for part, limit in SLOT_LIMITS.items():
        if waiting[part] and running[part] < limit:
            idle.setdefault(part, now)
            minutes = (now - idle[part]) / 60
            if minutes > IDLE_MINUTES:
                start = time.strftime("%H:%M", time.localtime(idle[part]))
                out.append(f"WARN {part}: slot(s) idle since {start} while jobs wait")
        else:
            idle.pop(part, None)
    return out


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def num(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def finite_median(values) -> float:
    """Median of the finite values (NaN = no estimate; statistics.median mis-sorts NaN)."""
    finite = [v for v in values if math.isfinite(v)]
    return statistics.median(finite) if finite else math.nan


def check_training(since_ts: float) -> list[str]:
    out = []
    for metrics in Path("outputs/train").rglob("metrics.csv"):
        if metrics.stat().st_mtime < since_ts:
            continue
        rows = read_csv(metrics)
        run = metrics.parent.relative_to("outputs/train")
        vals = [(int(r["step"]), num(r.get("val_nll", ""))) for r in rows if r.get("val_nll")]
        if any(not math.isfinite(v) for _, v in vals):
            out.append(f"ERROR training {run}: non-finite val NLL")
            continue
        # Single validation points jump by up to ~0.05 on the heavy-tailed authors' prior and recover;
        # only a rise that persists over RISE_CHECKS validations is a warning sign.
        if len(vals) > RISE_CHECKS:
            best = min(v for _, v in vals[:-RISE_CHECKS])
            step, last = vals[-1]
            if all(v > best + VAL_RISE for _, v in vals[-RISE_CHECKS:]):
                out.append(f"WARN training {run}: val NLL {last:.3f} at step {step}, above the best {best:.3f} for {RISE_CHECKS} checks")
        done = (metrics.parent / "checkpoint_latest.pt").exists() and rows and any(
            "Results in outputs/train/" + str(run) in p.read_text(errors="ignore")
            for p in Path("logs").glob(f"train-{str(run).replace('/', '-')}-*.out"))
        if done and vals:
            out.append(f"NOTE training {run} finished: step {vals[-1][0]}, val NLL {vals[-1][1]:.4f}")
    return out


def check_evals(since_ts: float) -> list[str]:
    out = []
    for group in Path("outputs/eval").iterdir():
        scores = group / "scores"
        if not scores.is_dir():
            continue
        medians: dict[str, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
        fresh = set()
        for f in scores.glob("*.csv"):
            method, _, seed = f.stem.rpartition("-s")
            if not seed.isdigit() or time.time() - f.stat().st_mtime < STABLE_MINUTES * 60:
                continue  # still being written: report once it is stable
            rows = read_csv(f)
            by_ds = defaultdict(list)
            for r in rows:
                by_ds[r["dataset"]].append(r)
            for ds, rs in by_ds.items():
                cate = finite_median(num(r["cate_nmse"]) for r in rs)
                outcome = finite_median(num(r["outcome_nmse"]) for r in rs)
                medians[method][ds][int(seed)] = cate
                if f.stat().st_mtime >= since_ts:
                    fresh.add((method, int(seed)))
                    if cate > BROKEN_NMSE or outcome > BROKEN_NMSE:
                        out.append(f"WARN eval {group.name}/{f.stem} {ds}: median CATE NMSE {cate:.3g}, outcome NMSE {outcome:.3g} (> {BROKEN_NMSE}: broken?)")
            if f.stat().st_mtime >= since_ts:
                summary = ", ".join(f"{ds} {finite_median(num(r['cate_nmse']) for r in rs):.2g}" for ds, rs in sorted(by_ds.items()))
                out.append(f"NOTE eval {group.name}/{f.stem}: median CATE NMSE {summary}")
        for method, by_ds in medians.items():
            for ds, by_seed in by_ds.items():
                if len(by_seed) < 3:
                    continue
                for seed, v in by_seed.items():
                    others = [w for s, w in by_seed.items() if s != seed]
                    ref = finite_median(others)
                    if (method, seed) in fresh and ref > 0 and v > SEED_OUTLIER * ref:
                        out.append(f"WARN eval {group.name}/{method}-s{seed} {ds}: median CATE NMSE {v:.3g} vs {ref:.3g} for the other seeds")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--since", default=time.strftime("%Y-%m-%dT00:00"), help="Only jobs and files since then.")
    parser.add_argument("--all", action="store_true", help="Print every finding, also those printed before.")
    args = parser.parse_args()
    since_ts = time.mktime(time.strptime(args.since, "%Y-%m-%dT%H:%M"))

    STATE.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    seen = set(state.get("seen", []))
    acct, queue = jobs(args.since)
    findings = check_jobs(acct, queue, state) + check_training(since_ts) + check_evals(since_ts)
    new = [f for f in findings if args.all or f not in seen]
    for f in new:
        print(f)
    notes = [f for f in new if f.startswith("NOTE")]
    if notes:
        with NOTES.open("a") as fh:
            fh.write("".join(f"{time.strftime('%Y-%m-%d %H:%M')} {n}\n" for n in notes))
    state["seen"] = sorted(seen | set(findings))
    STATE.write_text(json.dumps(state, indent=1))


if __name__ == "__main__":
    main()
