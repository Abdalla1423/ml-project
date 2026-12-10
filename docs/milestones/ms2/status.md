# Milestone 2 status

Newest entries on top. Format: `YYYY-MM-DD (person): what was done / what is next`.
Reference requirement IDs from `requirements.md` (e.g. I1, R3).

## Log

- 2026-12-10 (B): Prior analysis recorded (`docs/paper-notes.md`, "The authors' prior vs. ours";
  D14 open; D7: supervisor allows all Do-PFN / Do-PFN-prior code). **Bug found: Dont-PFN was trained
  with the random intervention treatment in its query rows but the factual outcome as target**, so all
  Dont-PFN runs so far are invalid (Do-PFN runs are fine). First pilot: more confounding in our prior
  hardly helps; our Do-PFN matches the authors' model on our prior but is 10-100x worse on the case
  studies. Run plan with expectations and decision rules in `plan.md` ("Run plan after the prior
  analysis"), waiting for review. Large heuristic pilot run cancelled.

- 2026-12-10 (B): Pilot before deciding on the prior and the model size. Early check: our Do-PFN
  is not better than Dont-PFN on the confounder case studies, while the authors' model is far better.
  Likely cause: our prior has a confounder of t and y in only 28% of datasets but a mediator in 82%.
  New prior option `treatment.confounder_prob` (default 0 = graphs unchanged, tested): at 0.8, 62%
  of datasets have a confounder (`configs/data/prior_confounded.yaml`). Pilot, 4000 steps each
  (`configs/train/pilot/`): Do-PFN old prior; Do-PFN and Dont-PFN new prior; Do-PFN new prior with
  the authors' model size (d_model 192, 12 layers, 6 heads, d_ff 768, 100 bins: 7.35M parameters
  vs. 7.34M in their checkpoint; ours 1.1M; see `docs/paper-notes.md`). Evaluated with
  `configs/eval/pilot_*.yaml` on the ms2 test data. The follow-up jobs of the main runs (s0
  continuation, s3, s4) are on hold until the pilot decides. Next: compare, then decide on prior,
  size, steps and retraining.

- 2026-12-10 (B): `train_apply` (I1–I5, `dopfn.experiment`), ms2 evaluation
  (`scripts/evaluate_ms2.py`, `configs/eval/ms2.yaml`: per-dataset outcome/CATE/ATE NMSE normalized
  by the outcome range, wall time) and report material (`scripts/make_ms2_report.py`: box plots,
  median [95% CI] ± seed std tables, Wilcoxon + Holm, best/median/worst, cost, `setup.json` for L1).
  Case-study grouping for R4 from the stored graphs (D13): only Unobserved Confounder hides a
  confounder; Front-Door = Back-Door structure in the authors' data. Cluster: per user at most 2
  running jobs per teaching partition (2h, 5h; 2d and 7d: 1), so runs are spread over partitions
  (`--partition`). Running: Do-PFN / Dont-PFN seed 0 (RTX 3090, ~190 steps/min, ~2.6 h per run);
  queued: seeds 1–2; baselines evaluating. After 2500 steps: validation CATE MSE Do-PFN 0.17,
  Dont-PFN 0.76, group means 0.20. Next: seeds 3–4, continue seed 0, evaluation, report material.

- 2026-12-10 (B): Baselines for R2. `SLearner` / `TLearner` (`dopfn.baselines.metalearners`) with
  TabPFN (v2) via `tabpfn==2.0.9` (D11); `AuthorsDoPFN` (`dopfn.baselines.reference`) wraps the
  authors' `DoPFNRegressor` (weights via `hydra.sh artifacts`; one import in `Do-PFN/model/layer.py`
  fixed for newer torch, see `docs/third-party.md`). All checked locally with real TabPFN and the
  real weights (`tests/test_baselines.py`). Cluster: account `pml14` set up (repo clone, containers);
  the container build failed because of `APPTAINER_BINDPATH` and is fixed; separate TabPFN container
  (`setup --tabpfn`, `test --tabpfn`). Next: tests on the cluster, first Do-PFN / Dont-PFN runs,
  `train_apply`.

- 2026-12-10 (B): Dont-PFN set up (I6). `configs/train/do_pfn.yaml` and `dont_pfn.yaml` are the
  ms1 default config (30000 steps) and differ only in `train.target` and `out_dir`, checked by
  `test_ms2_configs_differ_only_in_target`. With the same seed both models see exactly the same prior
  datasets (`test_dont_pfn_sees_the_same_data_as_do_pfn`), so per-seed comparisons are paired.
  `cluster/hydra.sh train --seed N` for several seeds; resuming a run with another seed or target
  is refused (`test_resume_refuses_other_seed_or_target`). Next: S- and T-learner, `DoPFNRegressor`
  wrapper.

- 2026-12-10 (B): ms2 set up: sheet copied in, `requirements.md` written from the sheet plus the
  ms1 feedback (L1–L3), team split proposed in `plan.md` (B all code, A and C the report),
  decisions D10–D12 opened, `docs/paper-notes.md` extended with the parts of the paper ms2 needs.
  Next: team agrees on the split; B checks TabPFN and the Do-PFN weights on the cluster and starts
  the Do-PFN / Dont-PFN training runs.

## Open blockers

- Team split (`plan.md`) not yet agreed.
- D11: TabPFN (v2) on the cluster not yet checked.
