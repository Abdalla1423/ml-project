# Milestone 2 requirements: Reproducing a Result

Source: `sheet.pdf` in this folder (copied in on 2026-12-10). This checklist is used to verify the
submission. Tick an item only when its acceptance criterion is met, and note the proof (test, file,
figure) after it.

The items follow the sheet. The **"Accept:" criteria are our own** interpretation (tests, file
paths). Section "Lessons from ms1" is not on the sheet; it comes from the ms1 feedback (see
`../ms1/status.md`, 2026-12-10) and is binding for us because the same graders read the report.

**Grading:** Implementation 1 point, Report 9 points (Methodology 2, Results 4, Discussion 3).

**Goal.** Reproduce two results of the paper at small scale, building on the ms1 prototype. Absolute
numbers need not match the paper; what matters is whether the *qualitative* findings hold at our
scale, and how confident we can be about it.

- [ ] **G1. Do-PFN vs. Dont-PFN** (paper Section 4.2, Figure 3). Do-PFN predicts interventional
  outcomes much better than Dont-PFN, except on Common Effect, where treatment and covariates are
  independent (Appendix E.4, Figure 16). Accept: R3 done; the report states for each case study
  whether this holds for our models.
- [ ] **G2. CATE estimation** (paper Section 4.3). Our model's CATE compared to the S- and T-learner
  on the case studies. Accept: R4 done; the report states whether our model beats them, and where.
- [ ] **G3. Confidence.** For G1 and G2, the report says how sure we are (seeds, significance).
  Accept: R5 done.

## Implementation (1 pt)

Signature: `def train_apply(method='do-pfn', dataset='observed_confounder', ...)`. Location and
return format: decision D10.

- [x] **I1. Signature.** `train_apply` exists with the parameters `method='do-pfn'` and
  `dataset='observed_confounder'`; every additional parameter has a default value. Accept: a test
  checks the signature and that all parameters have defaults.
  Proof: `tests/test_experiment.py::test_train_apply_signature`.
- [x] **I2. Loads the data.** The data of `dataset` comes from `load_data` (case studies and the
  prior). Accept: test on a small local dataset.
  Proof: `test_group_means_on_prior_test_data`, `test_every_case_study_has_test_data` (passed on Hydra).
- [x] **I3. Trains or loads a stored checkpoint.** For `do-pfn` and `dont-pfn`, a stored checkpoint
  is used if given or found, otherwise the model is trained. Accept: test with a tiny training budget
  and with a stored checkpoint.
  Proof: `test_trains_when_no_checkpoint_then_reuses_it`, `test_missing_checkpoint_without_training_raises`.
- [x] **I4. Returns interventional outcomes and CATEs for the test data of `dataset`.** Accept: a test
  checks that predictions are aligned with the query rows of every test dataset (shape `(n,)` each).
  Proof: `_check_aligned` in `tests/test_experiment.py`.
- [x] **I5. Methods.** At least `'do-pfn'`, `'dont-pfn'`, `'s-learner'`, `'t-learner'`. Also
  supported (needed for R2): the difference of group means and the authors' pre-trained Do-PFN
  (`DoPFNRegressor`). Accept: a test runs every method on small data (TabPFN-based methods skipped
  when TabPFN or its weights are not available locally).
  Proof: `test_methods_cover_the_sheet`, `test_tabpfn_learners`, `test_trains_when_no_checkpoint_then_reuses_it`,
  `tests/test_baselines.py::test_authors_do_pfn_reference`.
- [x] **I6. Same architecture, prior and budget for Do-PFN and Dont-PFN.** Only the training target
  differs (interventional vs. observational outcomes of the query rows, `train.target`). Accept: a
  test loads both training configs and checks they differ only in `target` (and the run name); the
  stored checkpoints carry their config.
  Proof so far: `configs/train/do_pfn.yaml`, `dont_pfn.yaml`; `test_ms2_configs_differ_only_in_target`,
  `test_dont_pfn_sees_the_same_data_as_do_pfn`; checkpoints store `train_config`. The training logs of
  the cluster result runs print identical configs except `target` and `out_dir` (checked 2026-12-10).
- [x] **I7. Runs on the cluster, no notebooks.** Accept: `train_apply` and the ms2 evaluation run on
  Hydra, noted in `status.md`; `git ls-files '*.ipynb'` is empty.
  Proof: on Hydra `logs/test-5443879.out` (86 passed), `logs/test-tabpfn-5443880.out` (89 passed); ms2
  evaluation on Hydra (`status.md`); no notebooks in git. Rerun on the submitted commit (S2).

## Results (report, 4 pts; code produces the numbers)

"So that your results are comparable to the paper and to Milestone 1, all comparisons must include
at least the following" (sheet).

- [ ] **R1. Metrics.** Normalized MSE of the paper (Appendix D.2) for interventional outcomes and
  for CATE, **both normalized by the range of the true interventional outcomes of the dataset**.
  Median over datasets **together with the distribution**, as in the paper. An ATE, if reported,
  uses the same normalized error (not the relative ATE error, see L3). Accept: the ms2 evaluation
  writes per-dataset scores (CSV) and the tables/plots are made from them.
- [ ] **R2. Baselines.** All of:
  - Dont-PFN (outcomes **and** CATE),
  - S-learner with the pre-trained TabPFN (v2) as base learner (paper Appendix D.3.2). Its outcome
    predictions are the paper's "TabPFN (v2)" baseline and belong in the outcome comparison,
  - T-learner with TabPFN (v2),
  - difference of group means (ms1),
  - the authors' pre-trained Do-PFN (`DoPFNRegressor`) as a reference for what is achievable.
  Accept: every method appears in the outcome and CATE results (where it produces that quantity).
- [ ] **R3. Do-PFN vs. Dont-PFN per case study**, including Common Effect, over many sampled
  datasets, with box or violin plots. Accept: figure in the report covering all seven case studies.
- [ ] **R4. CATE per case study**: our model vs. S- and T-learner (and the other baselines).
  Distinguish case studies **with and without unobserved confounding**. Accept: figure/table grouped
  that way; the grouping is justified from the graphs (paper Figure 2, our case-study figure).
- [ ] **R5. Variance.** Several training seeds for our models; report the spread. Are the
  differences significant? Accept: number of seeds and test as in decision D12; every table entry has
  an uncertainty (see L3).
- [ ] **R6. Best, median and worst cases of our model**, shown (e.g. with `show` and prediction
  overlays). For the worst cases: what went wrong. Accept: figure + explanation in the report.

## Methodology (report, 2 pts)

- [ ] **(report) Methods.** Short description of Do-PFN, Dont-PFN, S- and T-learner (with their base
  learners), group means, the authors' Do-PFN.
- [ ] **(report) Experimental setup.** Model size, prior, number of training steps, compute, case
  studies. Where and why it differs from the paper.
- [ ] **(report) Hyperparameters.** How each one was chosen, including those of the baselines.
  Do not copy values from the paper; justify each choice.

## Discussion (report, 3 pts)

- [ ] **(report) Agreement with the paper.** If not, possible reasons (scale, budget, prior,
  implementation, noise).
- [ ] **(report) Failure modes.** Why Dont-PFN fails where it does, why the S- and T-learners fail
  where they do, related to the causal structure of the case studies.
- [ ] **(report) Cost and recommendation.** Cost of training and applying our model vs. the
  baselines (measured: wall-clock time, hardware). When would we use which method?

## Lessons from ms1 (from the ms1 feedback, not on the sheet)

- [ ] **L1. The report matches the code** (ms1: −5 points, the report said case-study queries use
  `x_int`, the code uses `x_obs`). Accept: every statement in Methodology about data, model, training
  and evaluation checked against the code by the person who wrote that code; setup numbers (steps,
  model size, number of datasets, seeds, times) taken from a file generated from configs and logs,
  not typed by hand.
- [ ] **L2. Style** (ms1: −4 points). Accept: numbers rounded (e.g. 2 significant digits), generated
  tables already rounded; text focused on findings and learnings, no unnecessary detail.
- [ ] **L3. Metrics** (ms1: −3 points). Accept: only normalized MSE (no relative ATE error, which
  explodes for ATE → 0); medians and distributions instead of only means; every table entry with an
  uncertainty (std over seeds or a spread over datasets).

## Formal

- [ ] **(report)** ≤ 10 pages (longer reports are not accepted), course LaTeX template from ISIS,
  no code in the report.

## Submission

- [ ] **S1.** All items above ticked or explicitly marked as not achieved (with reason) in `status.md`.
- [ ] **S2.** `pytest` passes on the submitted commit.
- [x] **S3.** Repo (from ms1) shared with `marvinsxtr`. Proof: collaborator list (`gh api`, 2026-12-10).
- [ ] **S4.** Submitted commit tagged `ms2` and the tag pushed (`git push origin ms2`).
- [ ] **S5.** Report PDF submitted via ISIS.
