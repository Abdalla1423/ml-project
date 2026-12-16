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
| G1 Do vs. Dont | results done | All seeds, `tab_significance.md` in `docs/milestones/ms2/report/{authors,ours}/` (holds rule: p_Holm < 0.01 and >= 4/5 seeds). Authors' prior: Do-PFN better on all six case studies with a link between treatment and covariates (outcome ratio Do/Dont 0.18-0.58, 5/5 seeds, p_Holm < 1e-11) and on the held-out prior; Common Effect no clear difference (ratio 1.0), as in the paper. Our prior: does **not** hold; Dont-PFN better on Observed Confounder, Back-Door, Front-Door (ratio 1.6-2.0), Do better only on Observed Mediator (0.68); Confounder + Mediator, Common Effect, Unobserved Confounder no clear difference. `fig_prior_ratio`. Missing: report text. |
| G2 CATE vs. S/T | results done | Authors' prior: Do-PFN's CATE error below S-learner (ratio 0.15-0.39) and T-learner on all case studies except Common Effect (no clear difference), incl. Unobserved Confounder (0.34 vs. S, 0.22 vs. T); 5/5 seeds. Our prior: S-learner better on 5 of 7 (not Observed Mediator, Unobserved Confounder). `tab_cate`, `fig_cate`. |
| G3 Confidence | results done | Median [95% bootstrap CI] ± seed std (`tab_*`), Wilcoxon + Holm and seeds agreeing (`tab_significance`), `fig_seed_spread`. Missing: report text. |
| I1 Signature | done | `tests/test_experiment.py::test_train_apply_signature`. |
| I2 Loads data | done | `test_group_means_on_prior_test_data`, `test_every_case_study_has_test_data` (ran on Hydra, `logs/test-5443879.out`). |
| I3 Train or load | done | `test_trains_when_no_checkpoint_then_reuses_it`, `test_missing_checkpoint_without_training_raises`. |
| I4 Aligned outputs | done | `_check_aligned` in the tests above (shape `(n,)` per test dataset). |
| I5 Methods | done | `METHODS` in `dopfn/experiment.py`; tests for do-pfn, group-means, S-/T-learner (`test_tabpfn_learners`), authors' model (`tests/test_baselines.py::test_authors_do_pfn_reference`). |
| I6 Same setup | done | `test_ms2_configs_differ_only_in_target` (both priors), `test_dont_pfn_sees_the_same_data_as_do_pfn`; the training logs of the cluster runs print identical configs except `target` and `out_dir`. |
| I7 Cluster, no notebooks | done | Test suite on Hydra: 86 passed (`logs/test-5443879.out`), 89 passed in the TabPFN container (`logs/test-tabpfn-5443880.out`); ms2 evaluation ran on Hydra; `git ls-files '*.ipynb'` empty. Rerun on the submitted commit (S2). |
| R1 Metrics | code done | `dopfn.evaluation.metrics.dataset_scores` (all errors / squared range of the true interventional outcomes, ATE with the same normalization); per-dataset CSVs from `scripts/evaluate_ms2.py`. |
| R2 Baselines | done | S-/T-learner (3 seeds), group means, authors' model on all case studies and both prior test sets; on the authors' prior test set 1 of 256 datasets has a one-group context (no estimate for the baselines, n = 255 in those comparisons). |
| R3 Do vs. Dont figure | done | `fig_do_vs_dont` for both priors in `docs/milestones/ms2/report/{authors,ours}/`. |
| R4 CATE grouped | done | `fig_cate`, Unobserved Confounder marked as the only hidden confounder (D13). |
| R5 Variance | done | All 5 seeds of Do and Dont on both priors evaluated; seed std, per-seed check and Holm in `tab_*`, `fig_seed_spread`. |
| R6 Best/median/worst | figure and analysis done | `fig_cases` (picked by seed-mean CATE). Worst case on both priors: Observed Mediator #34; mostly the normalization (log 2026-12-16). Missing: report text. |
| Methodology | open (report) | Material: `plan.md` (pilot, re-check of the setup, bin-border bug, budget runs), `docs/paper-notes.md` (authors' recipe from their checkpoint). |
| Discussion | open (report) | Cost done on one A100 (`tab_cost.md`): Do-/Dont-PFN 0.008 s per dataset, authors' model 0.32 s, S-/T-learner 0.87/1.2 s; training about 70 min per run. |
| L1 Report = code | code done | `setup.json` from configs and logs (`make_ms2_report.py`). The report check itself is open. |
| L2 Style | code done | Tables rounded to 2 significant digits (`sig`). |
| L3 Metrics | code done | Only normalized MSE; median [95% CI] ± seed std. |
| Formal | open | Report. |
| S1 | open | This table. |
| S2 | open | Full `pytest` on the submitted commit. |
| S3 | done | `marvinsxtr` is a collaborator of the GitHub repo (checked with `gh api`). |
| S4, S5 | open | Tag `ms2`, ISIS. |

## Run tracker (updated 2026-12-12, 11:30; cluster state from `sacct`/`squeue`)

| Runs | State | Expected |
|---|---|---|
| Our prior, 1.1M, 30k: Do-PFN s0-s4 | trained and evaluated | done |
| Our prior, 1.1M, 30k: Dont-PFN s0-s4 | trained and evaluated | done |
| Authors' prior, 1.1M, 30k: Do-PFN s0-s4 | trained and evaluated | done |
| Authors' prior, 1.1M, 30k: Dont-PFN s0-s4 | trained and evaluated | done |
| Baselines on the case studies and our prior test set | evaluated | done |
| Baselines on the authors' prior test set | evaluated (job 5449076) | done |
| Budget 100k, Do + Dont, both priors (seed 0) | trained and evaluated (`tab_budget.md`) | done |
| Size 7.35M at 30k, Do + Dont, both priors (seed 0) | trained and evaluated (`tab_budget.md`) | done |
| Paper recipe: timing test | done: 0.18 s/step on an A100 (job 5447980), so about 13.5 h per run | done |
| Prior test (our prior, hard assignment, 1.1M, 30k): Do + Dont s0-s4 | trained and evaluated (job 5452354; seed 2 split into two 1-GPU jobs, the cluster was full); report material in `report/threshold/` | done |
| Bin test (7.35M, 1000 bins instead of 100, authors' prior, 30k): Do + Dont s0 | trained and evaluated (5452143 hit the 2h limit on 4 CPU cores, finished by 5456301 with 16) | done |
| Bin test follow-up (7.35M, 1000 bins, 100k, authors' prior): Do + Dont s0 | trained and evaluated (5456302) | done |
| Paper recipe: Do + Dont (seed 0) | trained (262144 steps each) and evaluated (job 5448454, `outputs/eval/paper`) | done |
| Second prior test (hard assignment + the authors' noise levels, 1.1M, 30k): Do + Dont s0-s4 | trained and evaluated (5456954); report material in `report/threshold-noise/` | done |
| Third prior test (only the authors' noise, soft assignment kept, 1.1M, 30k): Do + Dont s0-s4 | trained and evaluated (5458019, `configs/eval/ms2_noise.yaml`); report material in `report/noise/` | done |
| Paper recipe with 1000 bins (only `n_bins` changed, `configs/train/paper/*_1000bins.yaml`): Do + Dont s0 | trained (262144 steps each) and evaluated (5456921, `outputs/eval/paper-1000bins`) | done |

Checks by the monitoring script (`cluster/check_runs.py`, every 5 min) land in
`outputs/health/notes.log` on Hydra.

**Next joint review (Abdalla + B): 2026-12-11 morning.** All result runs, budget and size pairs
evaluated: G1/G2 per prior, does budget or size change the finding.

## Log

- 2026-12-16 (B): R6 worst case checked (stored predictions on Hydra, one-off script): Observed
  Mediator #34 has 319 context rows, 98% treated (6 untreated); all 80 query rows are under
  do(t = 0), where the true outcome is almost constant (range 0.0022), and the errors are divided
  by that range squared. True CATE -0.636; Do-PFN on the authors' prior predicts -0.633 to -0.650
  (5 seeds), a 2% error that becomes a normalized MSE of 0.1-34. Group means and T-learner about
  0.01, S-learner predicts -0.07 (NMSE 6.4e4). So the worst case comes mostly from the
  normalization. `report-brief.md` written: context for the report (goals, runs and why, results,
  outline, code changes, open items).
- 2026-12-12 (B): Third prior test done (only the authors' noise, 5 seeds, `report/noise/`):
  Do-PFN beats Dont-PFN on 3 case studies (Observed Mediator, Common Effect, Unobserved
  Confounder; outcome), no clear difference on 4, Dont nowhere; the same count as the assignment
  alone (3/4/0). Only both changes together give 7/0/0 (`report/ours/tab_prior_overview.md`): each
  change alone removes Dont-PFN's wins, both are needed for Do-PFN to win everywhere. Against the
  S-learner the noise alone is weak (CATE: S-learner better on 6 of 7). Paper recipe with 1000 bins
  (7.35M, 262k steps, seed 0, `report/authors/tab_budget.md`): Do-PFN's CATE error at or below the
  authors' model on every case study (e.g. Back-Door 5.1e-5 vs. 6.9e-5, Observed Mediator 1.5e-4 vs.
  1.9e-3, Unobserved Confounder 4.6e-3 vs. 4.5e-3), about the same as 100k steps with 1000 bins;
  Do beats Dont on six case studies (ratios 0.26-0.78), Common Effect no difference (ratio 1.0,
  p 0.05), as for the authors' model. So the gap of the first paper-recipe run was the 100 bins, not
  the steps. Report material regenerated (`cluster/ms2_report.sh`, new block `report/noise/`).
- 2026-12-12 (B): Third prior test queued (only the authors' noise, `configs/data/prior_noise.yaml`):
  the second test changed assignment and noise together, so it cannot say whether the noise alone
  suffices; with this run the prior tests form a 2x2 design (assignment x noise). Report material
  updated: `report/ours/fig_prior_overview` and `tab_prior_overview.md` (Do vs. Dont per case study
  for our prior, the prior tests and the authors' prior), budget table of `report/authors/` with
  the 1000-bin runs and the paper recipe (`cluster/ms2_report.sh`).
- 2026-12-12 (B): Second prior test done (hard assignment + the authors' noise, 5 seeds,
  `report/threshold-noise/`): Do-PFN beats Dont-PFN on all seven case studies, outcome and CATE,
  5/5 seeds each (outcome ratios 0.27-0.66, Common Effect 0.96). With only the assignment it was 3
  of 7, on our unchanged prior Dont won on 3. So assignment plus noise explain why G1 fails on our
  prior. Against the S-learner it is still weaker than on the authors' prior (better on Observed
  Mediator and Unobserved Confounder, no clear difference on four, worse on Common Effect); the
  rest is mechanisms and graph. Bin test 100k (7.35M, 1000 bins, seed 0): Do-PFN improves further
  over 30k and its CATE error is at or below the authors' model on every case study (e.g. Back-Door
  5.4e-5 vs. 6.9e-5, Observed Confounder 9.0e-5 vs. 1.1e-4, Unobserved Confounder 4.6e-3 vs.
  4.5e-3); Do beats Dont everywhere (p <= 6e-9).
- 2026-12-11 (B): Second prior test queued (`configs/data/prior_threshold_noise.yaml`): the hard
  assignment explains why Dont won on our prior but not the whole gap (Do wins on 3 case studies,
  on the authors' prior on 6). Next candidate from paper-notes.md ("Differences"): noise, ours about
  4x the authors' std (paper Figure 4: 2x the variance hurts). Only change: root std U[1, 3],
  non-root std Exponential(rate 20) (mean 0.05, as 0.3 * Beta(1, 5)). Also checked: the authors'
  checkpoint has 100 bins with outer bins 46 and 246 wide (ours 19 and 23), so wide outer bins are
  not the difference by themselves; their model puts little mass there. Paper-recipe validation
  NLL improved until the last step (Do -0.140, Dont -0.430), so it was not trained too long.
- 2026-12-11 (B): Bin test (7.35M, 30k, authors' prior, seed 0): the bins were the cause. With 1000
  bins instead of 100, Do-PFN's median outcome NMSE drops 5-15x on the case studies (e.g.
  Observed Confounder 0.015 -> 0.00094) and Do beats Dont clearly again (Wilcoxon p <= 1e-9 on five
  case studies, Common Effect ratio 1.0), as with the 1.1M model. Its CATE error is close to the
  authors' model (Back-Door 6.4e-5 vs. 6.9e-5, Front-Door 7.6e-5 vs. 7.1e-5; Observed Confounder
  2x, Unobserved Confounder 1.4x). The paper-recipe run also has 100 bins, so its gap to the
  authors' model is likely the same bin effect.
- 2026-12-11 (B): Prior test done (our prior with hard assignment, 5 seeds, `report/threshold/`):
  Dont-PFN is no longer better on any case study (ours: on Observed Confounder, Back-Door,
  Front-Door). Do-PFN is better on Observed Mediator, Common Effect and Unobserved Confounder
  (outcome, holds rule) and not clearly different on the other four (outcome ratios 0.84-0.98).
  So the soft assignment explains why Dont won on our prior, but not the whole gap to the authors'
  prior (there Do wins on six). Paper recipe done (7.35M, 262k steps, authors' prior, seed 0,
  `outputs/eval/paper`): Do beats Dont on every test set (Wilcoxon p <= 1e-5; median outcome ratio
  0.30-0.76 on the case studies vs. 0.43-0.87 at 30k), Do-PFN's error is about half that of the 30k
  run on most case studies; still 2-7x the authors' model except Observed Mediator (better) and
  Unobserved Confounder and the prior test sets (equal).
- 2026-12-11 (B): The 7.35M model at 30k has a better validation NLL than the 1.1M model but 5x
  worse point predictions (val outcome MSE 3.8 vs. 0.73, CATE 5.9 vs. 1.1, `metrics.csv`), so
  "undertrained" does not fit. It has 100 bins (1.1M: 1000); bins hold equal shares of the training
  outcomes, so the two outer bins hold 1% each and are 26 and 46 wide, and mass there pulls the mean
  prediction away. Bin test agreed and queued: the same runs with 1000 bins (only change). The paper
  recipe also has 100 bins: read its results with this in mind.

- 2026-12-11 (B): Joint review: main message agreed ("the paper's results reproduce with the
  authors' prior, not with ours; the prior is what matters"). Test of the explanation agreed: our
  prior with hard treatment assignment, one change (plan.md, "Test: hard treatment assignment");
  code, configs and tests done (default prior data unchanged, checked byte for byte), 10 runs queued.

- 2026-12-11 (B): All result runs, budget and size pairs evaluated; report material for both
  priors in `docs/milestones/ms2/report/{authors,ours}/` (`cluster/ms2_report.sh`; cost from the
  same-GPU timing run, `--cost-eval-dir`). Authors' prior: G1 and G2 hold as in the paper (Common
  Effect no clear difference). Our prior: G1 does not hold, and neither 100k steps nor 7.35M
  parameters change that (`tab_budget.md`). On the authors' prior the 7.35M model at 30k steps shows
  a smaller Do/Dont gap than the 1.1M model (one seed; for the review). Fixed: the monitoring
  script's medians ignore NaN; box-plot y-label once per figure. Next: joint review.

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
