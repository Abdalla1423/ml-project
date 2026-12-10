# Milestone 2 status

Newest entries on top. Format: `YYYY-MM-DD (person): what was done / what is next`.
Reference requirement IDs from `requirements.md` (e.g. I1, R3).

## Requirements check (2026-12-10, 18:00, B)

Each item checked against the code, the tests, the cluster logs and the evaluation CSVs
(`outputs/eval/*/scores/` on Hydra), not from memory. Numbers are median normalized MSE over the
100 datasets of a case study. "Prelim." = not all seeds finished yet.

**Scope of the result runs** (frame of the sheet: small scale, ms1 prototype). Main result: the
ms1 model (1.1M parameters), Do-PFN and Dont-PFN, 30000 steps, 5 seeds each, on our prior
(`configs/train/{do,dont}_pfn.yaml`) and on the authors' prior (`*_authors.yaml`). Budget runs
(100k steps; 7.35M parameters at 30k, seed 0) are only evidence for the Methodology section.

| Item | State | Proof / what is missing |
|---|---|---|
| G1 Do vs. Dont | prelim. | Authors' prior (seed 4, paired per dataset): Do-PFN better on all six case studies with a link between treatment and covariates (median ratio Do/Dont 0.20-0.61, Do better on 83-94% of datasets, Wilcoxon p < 1e-8); Common Effect equal (ratio 1.00, p = 0.25), as in the paper. Our prior (seed 2): does **not** hold; Dont-PFN better on Observed Confounder, Confounder + Mediator, Back-Door, Front-Door (ratio 1.7-2.3); Do better only on Observed Mediator (0.60). Missing: seeds 0-4 of every model, report text. |
| G2 CATE vs. S/T | prelim. | Authors' prior (Do-PFN s0, s4): lower median CATE error than the S-learner on 6 of 7 case studies (e.g. Back-Door 0.0002 vs. 0.0015, Unobserved Confounder 0.0097 vs. 0.032), equal on Common Effect; T-learner worse everywhere except Common Effect. Our prior: the S-learner beats our Do-PFN on 5 of 7. Medians only, no test yet. |
| G3 Confidence | open | Needs R5 (all seeds). |
| I1 Signature | done | `tests/test_experiment.py::test_train_apply_signature`. |
| I2 Loads data | done | `test_group_means_on_prior_test_data`, `test_every_case_study_has_test_data` (ran on Hydra, `logs/test-5443879.out`). |
| I3 Train or load | done | `test_trains_when_no_checkpoint_then_reuses_it`, `test_missing_checkpoint_without_training_raises`. |
| I4 Aligned outputs | done | `_check_aligned` in the tests above (shape `(n,)` per test dataset). |
| I5 Methods | done | `METHODS` in `dopfn/experiment.py`; tests for do-pfn, group-means, S-/T-learner (`test_tabpfn_learners`), authors' model (`tests/test_baselines.py::test_authors_do_pfn_reference`). |
| I6 Same setup | done | `test_ms2_configs_differ_only_in_target` (both priors), `test_dont_pfn_sees_the_same_data_as_do_pfn`; the training logs of the cluster runs print identical configs except `target` and `out_dir`. |
| I7 Cluster, no notebooks | done | Test suite on Hydra: 86 passed (`logs/test-5443879.out`), 89 passed in the TabPFN container (`logs/test-tabpfn-5443880.out`); ms2 evaluation ran on Hydra; `git ls-files '*.ipynb'` empty. Rerun on the submitted commit (S2). |
| R1 Metrics | code done | `dopfn.evaluation.metrics.dataset_scores` (all errors / squared range of the true interventional outcomes, ATE with the same normalization); per-dataset CSVs from `scripts/evaluate_ms2.py`. |
| R2 Baselines | mostly | S-/T-learner (3 seeds), group means, authors' model: all 700 case-study datasets + our prior test set, done. Missing: baselines on the authors' prior test set (job 5446170, waiting for a node); `make_ms2_report.py` now combines folders (`--eval-dir outputs/eval/ms2-authors outputs/eval/ms2`, first folder wins per method). |
| R3 Do vs. Dont figure | open | `fig_do_vs_dont` in `make_ms2_report.py`; not generated yet (waits for all seeds and the change in R2). |
| R4 CATE grouped | open | `fig_cate`, Unobserved Confounder marked as the only hidden confounder (D13); not generated yet. |
| R5 Variance | open | Seeds: our prior Do 5/5, Dont 1/5 evaluated; authors' prior Do 2/5, Dont 1/5 evaluated, rest training (done ~23:30). Wilcoxon + Holm and seed std in `make_ms2_report.py` (D12). |
| R6 Best/median/worst | open | `plot_cases` exists; the explanation of the worst cases is still to write. |
| Methodology | open (report) | Material: `plan.md` (pilot, re-check of the setup, bin-border bug, budget runs), `docs/paper-notes.md` (authors' recipe from their checkpoint). |
| Discussion | open (report) | Cost: inference times are measured on different hardware (our models on CPU nodes, TabPFN on an A100); either time our models on the A100 too or state it. |
| L1 Report = code | code done | `setup.json` from configs and logs (`make_ms2_report.py`). The report check itself is open. |
| L2 Style | code done | Tables rounded to 2 significant digits (`sig`). |
| L3 Metrics | code done | Only normalized MSE; median [95% CI] ± seed std. |
| Formal | open | Report. |
| S1 | open | This table. |
| S2 | open | Full `pytest` on the submitted commit. |
| S3 | done | `marvinsxtr` is a collaborator of the GitHub repo (checked with `gh api`). |
| S4, S5 | open | Tag `ms2`, ISIS. |

## Run tracker (updated 2026-12-10, 19:15; cluster state from `squeue` and `outputs/health/notes.log`)

| Runs | State | Expected |
|---|---|---|
| Our prior, 1.1M, 30k: Do-PFN s0-s4 | trained and evaluated | done |
| Our prior, 1.1M, 30k: Dont-PFN s0-s4 | s2 evaluated, s4 training, s0/s1/s3 queued (2h) | about 23:30, then eval |
| Authors' prior, 1.1M, 30k: Do-PFN s0-s4 | s0, s4 evaluated; s1, s3 training; s2 queued | about 23:30, then eval |
| Authors' prior, 1.1M, 30k: Dont-PFN s0-s4 | s3, s4 trained (s4 evaluated); s0-s2 queued (5h) | about 23:30, then eval |
| Baselines on the case studies and our prior test set | evaluated | done |
| Baselines on the authors' prior test set | moved from 7d (no free node since 16:00) to 2h, job 5448667 | tonight |
| Budget 100k, Do + Dont, both priors (seed 0) | Do running on both; Dont queued | 02:00-03:00 |
| Size 7.35M at 30k, Do + Dont, both priors (seed 0) | authors' Do running; the rest queued | 00:30-03:00 |
| Paper recipe: timing test | done: 0.18 s/step on an A100 (job 5447980), so about 13.5 h per run | done |
| Paper recipe: Do + Dont (seed 0) | queued: Do on 2d after the 100k Dont run, Dont on 5h in 4 chained pieces; eval chained (`configs/eval/paper.yaml`) | 12-11 afternoon/evening |

Checks by the monitoring script (`cluster/check_runs.py`, every 5 min) land in
`outputs/health/notes.log` on Hydra.

**Next joint review (Abdalla + B): 2026-12-11 morning.** All result runs, budget and size pairs
evaluated: G1/G2 per prior, does budget or size change the finding.

## Log

- 2026-12-10 (B): Repairs: the GPU timing job failed on the authors' model (their Triton layer norm
  needs a C compiler, the TabPFN container has none); `AuthorsDoPFN` now uses their own PyTorch
  fallback in that case (same computation), job rerun. Baselines on the authors' prior test set moved
  from 7d to 2h. Two leftover continuation jobs of finished runs cancelled. The rerun then failed at fp16: the
  fallback returned float32; it now casts back to the input dtype like their Triton path
  (`docs/third-party.md`), timing rerun as 5448929. The full test suite in the TabPFN container
  ran past the 15-min test partition; `hydra.sh test` now takes `--long` (2h) and pytest arguments.
  For the final full run (S2) use `bash cluster/hydra.sh test --tabpfn --long`. Timing of the
  authors' model now done (35 s for 100 datasets on the A100); `test_baselines.py` passes in the
  TabPFN container (13 tests).
  The baselines on the authors' prior test set failed: 1 of 256 datasets (index 40) has an
  all-treated context of 18 rows, which S/T-learner and group means cannot fit. Such a dataset now
  gets no estimate (NaN, `experiment.apply`); paired comparisons leave it out (n = 255 there), the
  test set and the Do-PFN results stay as they are. Rerun as 5449076.

- 2026-12-10 (B): Paper-recipe timing: 0.18 s/step on an A100, about 13.5 h per run; Do and Dont
  queued. `make_ms2_report.py` follows the analysis plan: several result folders, ratio with 95%
  interval, Holm per comparison, per-seed check and "holds" verdict (`tab_significance`), Do/Dont
  ratio on both priors (`fig_prior_ratio`, `--compare-eval-dir`), budget/size table (`--budget`),
  best/median/worst by seed-mean error; tested on the results so far (`tests/test_ms2_report.py`).

- 2026-12-10 (B): Analysis plan agreed (`plan.md`, "Analysis plan"; D12, D15 agreed). Dont-PFN
  partners added for the 100k and 7.35M budget runs (`configs/train/budget/*_dont.yaml`). Paper
  recipe prepared: `train.n_rows` (fixed rows per dataset, query rows = the rest, Algorithm 1),
  `configs/train/paper/`, `hydra.sh train --max-minutes`; timing test queued. Run tracker above.

- 2026-12-10 (B): Requirements check (table above). Docs brought up to date: `plan.md` "Current
  state" (scope, what is evidence only, what is dropped), D15 (scope, open), D14 and D11 updated,
  `docs/paper-notes.md` (what a one-to-one rerun of the authors' training could copy), I1-I7 and S3
  ticked in `requirements.md`; `train_apply` test now also trains Dont-PFN (I5). Next: agree on the
  analysis plan (what is compared and tested, the role of our prior), then the report material.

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

- Team split (`plan.md`) not yet marked as agreed.
- (Solved: D11, TabPFN (v2) runs on the cluster: S-/T-learner evaluated on an A100.)
