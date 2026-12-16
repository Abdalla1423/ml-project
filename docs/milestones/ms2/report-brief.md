# ms2 report brief

Context for writing the ms2 report: what the sheet asks, what we ran and why, what came out, where
the material is, and what is still open. State: 2026-12-17, all runs finished and evaluated, all
code and report material on `main`.

**Start here.**
- Run `git pull` on `main`.
- Read this file, then open `docs/milestones/ms2/report/`. It has one folder per result, and each
  folder's `README.md` lists its figures and tables with suggested captions.
- The details behind every point are in `docs/milestones/ms2/plan.md` (decisions and reasoning),
  `docs/milestones/ms2/status.md` (run tracker and log, newest first), `docs/decisions.md`
  (D10-D15) and `docs/paper-notes.md` (the paper, and how the authors' prior differs from ours).
- Paths: `plan.md`, `status.md`, `requirements.md` are in `docs/milestones/ms2/`. Short paths
  such as `authors/fig_cate`, `ours/tab_prior_overview.md` or `tab_cost.md` point into
  `docs/milestones/ms2/report/` (a bare table name exists in every result folder).

## 1. What the sheet asks

Reproduce two results of the paper **at small scale, building on the ms1 prototype**. Absolute
numbers need not match the paper. What counts is whether the qualitative findings hold and how sure
we are (`requirements.md`).

- **G1. Do-PFN vs. Dont-PFN** per case study (paper Section 4.2, Figure 3): Do-PFN should predict
  interventional outcomes much better, except on Common Effect.
- **G2. CATE** of our model vs. the S- and T-learner (Section 4.3), grouped by whether a case study
  has an unobserved confounder.
- **G3. Confidence:** seeds and significance for G1 and G2.

Grading: implementation 1 point, report 9 (Methodology 2, Results 4, Discussion 3). At most
10 pages, course LaTeX template from ISIS, no code. Lessons from the ms1 feedback (we lost 12 points
there, all in the report):
- **L1:** the report must match the code. Every setup number comes from `setup.json`, not typed by
  hand.
- **L2:** 2 significant digits, findings rather than detail.
- **L3:** only normalized MSE, medians with distributions, an uncertainty on every number.

Deadline: Sun 2026-12-20.

## 2. The main message

**Both paper results reproduce at small scale with the authors' training prior. With our ms1
prior they do not. The prior is the reason, not the model, the budget or the seeds.** Two tests
explain why:
- **Prior tests:** our prior needs two changes, both towards the authors' prior, before Do-PFN
  wins everywhere: a hard treatment cut-off and the authors' noise levels.
- **Budget and size tests:** more steps or a bigger model do not change the finding on our prior.
  The paper's own training recipe matches the authors' released model once the output has 1000 bins.

## 3. What we ran and why

All models are trained on the Hydra cluster. All are evaluated on the 7 case studies (100 test
datasets each) and on held-out prior data. Do-PFN and Dont-PFN always use identical configs, with
one difference: the training target (interventional vs. observational outcome of the query rows,
requirement I6).

| # | Runs | Why | Results in |
|---|---|---|---|
| 1 | **Main runs:** ms1 model (1.1M parameters), Do + Dont, 30k steps, 5 seeds, on our prior and on the authors' prior | G1, G2, G3. The sheet asks for small scale on the ms1 model. Our prior was the ms1 starting point; we rebuilt the authors' prior from their code (D14) because a 4000-step pilot showed only it reproduced Do > Dont | `report/ours/`, `report/authors/` |
| 2 | **Baselines:** S- and T-learner with TabPFN v2 (3 seeds), difference of group means, the authors' pre-trained Do-PFN | The sheet requires them (R2). The authors' model shows what is reachable | same folders |
| 3 | **Budget and size (seed 0):** 100k steps instead of 30k; 7.35M parameters at 30k; both priors | Rules out that the failure on our prior is too little training or too small a model | `tab_budget.md` |
| 4 | **Paper recipe (seed 0):** 7.35M, 262k steps, the authors' learning rate, warmup and batch shape, 100 bins, authors' prior | Does Do vs. Dont hold at the paper's budget, and how close do we get to the authors' model? | `authors/tab_budget.md` |
| 5 | **Bin test (seed 0):** 7.35M with 1000 bins instead of 100, at 30k and at 100k steps | The 7.35M model was unexpectedly worse than the 1.1M model; the suspect was the 100 output bins | `authors/tab_budget.md` |
| 6 | **Paper recipe with 1000 bins (seed 0)** | The paper-recipe run had the same 100-bin problem | `authors/tab_budget.md` |
| 7 | **Prior tests (1.1M, 30k, 5 seeds):** our prior with one change at a time: hard treatment cut-off; the authors' noise; both | Which part of the prior makes G1 fail on ours? The three runs form a 2x2 design (assignment x noise) | `report/threshold/`, `noise/`, `threshold-noise/`, `ours/tab_prior_overview.md` |

How we decide "holds" (agreed before all seeds were in, `plan.md` "Analysis plan"):
- **Unit:** one test dataset; a method's error on it is the mean over its seeds.
- **Test:** paired Wilcoxon test over the datasets of a case study, Holm-corrected over the case
  studies of one comparison.
- **Rule:** a difference counts if p_Holm < 0.01 and at least 4 of 5 seeds point the same way.
  "No difference" is reported as the ratio with its 95% interval.

## 4. Results

Errors are normalized MSE (squared error divided by the squared range of the true interventional
outcomes of the dataset). "Ratio" is the median per-dataset ratio Do/Dont; below 1 means Do-PFN is
better.

**G1 (Do vs. Dont), authors' prior: holds as in the paper.**
- Do-PFN is better on all six case studies where the treatment depends on the covariates: ratios
  0.18-0.58, 5/5 seeds, p_Holm < 1e-11.
- Common Effect shows no difference (ratio 1.0), as in the paper.
- Material: `authors/fig_do_vs_dont`, `tab_significance.md`.

**G1 on our prior: does not hold.**
- Dont-PFN is better on Observed Confounder, Back-Door and Front-Door (ratios 1.6-2.0).
- Do-PFN is better only on Observed Mediator (0.68).
- The rest show no clear difference.
- Material: `ours/`, `fig_prior_ratio` (both priors side by side).

**G2 (CATE vs. S-/T-learner), authors' prior: holds.**
- Do-PFN beats both learners on every case study except Common Effect (no clear difference).
- Against the S-learner the ratios are 0.15-0.39, including Unobserved Confounder (0.34 vs. S,
  0.22 vs. T).
- On our prior the S-learner is better on 5 of 7.
- Material: `fig_cate`, `tab_cate`. Unobserved Confounder is the only case study with a hidden
  confounder, checked from the stored graphs (D13).

**G3 (confidence).** 5 training seeds per model. Every table entry is a median [95% bootstrap CI]
± the std over seeds. All verdicts on the authors' prior hold in 5/5 seeds. Material:
`tab_significance.md`, `fig_seed_spread`.

**Why our prior fails (prior tests).** The table counts the case studies (out of 7) where Do wins,
where there is no clear difference, and where Dont wins. Source: `ours/tab_prior_overview.md`,
figure `ours/fig_prior_overview`.

| Training prior | Do / - / Dont (outcome) | Do / - / Dont (CATE) |
|---|---|---|
| our prior | 1 / 3 / 3 | 1 / 2 / 4 |
| + hard treatment cut-off | 3 / 4 / 0 | 3 / 4 / 0 |
| + authors' noise | 3 / 4 / 0 | 2 / 5 / 0 |
| + both | **7 / 0 / 0** | **7 / 0 / 0** |
| authors' prior | 6 / 1 / 0 | 6 / 1 / 0 |

What the two changes are:
- **Cut-off:** our prior assigns the treatment by a coin flip with probability sigmoid(logit), so
  treated and untreated units overlap everywhere. The authors' prior, and the case studies, cut a
  continuous cause at a threshold, so there is no overlap given the parents of t.
- **Noise:** ours has about 4x the noise std in non-root variables and less spread in the root
  causes.

Each change alone removes Dont-PFN's wins; only both together give Do-PFN the win everywhere. Our
reading, to be stated as a hypothesis: with a soft assignment and more noise, the observational and
interventional outcomes of our prior hardly differ, so training on the interventional target teaches
little that Dont-PFN does not also learn (prior statistics in D14 and `docs/paper-notes.md`).
Remaining gap: against the S-learner, "both" is still weaker than the authors' prior (better on 2
of 7); mechanisms and graphs differ too.

**Budget, size, bins, paper recipe.** Material: `*/tab_budget.md`, seed 0.
- **More compute does not fix our prior.** On our prior, 100k steps and the 7.35M model keep
  Dont-PFN ahead on Back-Door and Front-Door (ratios 1.5-2.1).
- **The 100 bins hurt the big model.** With 100 bins the outer bins are wide, and they pull the
  predicted mean. With 1000 bins the 7.35M model's error drops 5-15x.
- **The paper recipe matches the authors' model once it has 1000 bins.** Its CATE error is at or
  below the authors' released model on every case study, for example:
  - Back-Door 5.1e-5 vs. 6.9e-5;
  - Observed Mediator 1.5e-4 vs. 1.9e-3;
  - Unobserved Confounder 4.6e-3 vs. 4.5e-3.

  100k steps with 1000 bins gives about the same, so the paper recipe's gap was the bins, not the
  number of steps. The authors' model also uses 100 bins but with half-normal tails, and it puts
  little mass in the outer bins.
- Validation NLL of the paper recipe is best at the last step: not overtrained.

**R6 (best, median, worst case).** Figure: `fig_cases`.
- The worst case is the same dataset on both priors: Observed Mediator #34.
- Its context has 319 rows, 98% treated, so only 6 rows are untreated.
- All 80 query rows are under do(t = 0), where the true outcome is almost constant (range 0.0022).
  The error is divided by that range squared.
- The true CATE is -0.636. Do-PFN (authors' prior, 5 seeds) predicts -0.633 to -0.650, a 2% error,
  which becomes a normalized MSE of 0.1-34.
- So the worst case comes mostly from the normalization, not a wrong model.
- Group means and the T-learner get it nearly right (normalized MSE about 0.01). The S-learner
  predicts -0.07 and misses almost the whole effect.
- Source: a one-off check of the stored predictions on Hydra, `status.md` log 2026-12-16.

**Cost.** Source: `tab_cost.md`, all on one A100.
- Training: 67 min per Do-/Dont-PFN run.
- Inference per dataset: our models 0.008 s, the authors' model 0.32 s, S-/T-learner 0.87 / 1.2 s.
  TabPFN fits per dataset; our model is one forward pass.

## 5. Suggested report outline (10 pages)

| Section | Points | Content | Material |
|---|---|---|---|
| Introduction (0.5 p) | | Goal of ms2, main message | |
| Methodology (2.5 p) | 2 | Methods: Do-/Dont-PFN, S-/T-learner with TabPFN v2, group means, authors' model. Setup: model, both priors, steps, seeds, compute, case studies. Where and why we differ from the paper. Hyperparameters and how each was chosen (pilot, ms1, D11 for TabPFN). Evaluation: metric, holds rule | `setup.json`, `plan.md`, D11-D15, `paper-notes.md` |
| Results (4 p) | 4 | G1 per case study, both priors. G2 grouped by hidden confounding. G3 seeds and tests. R6 cases | `fig_do_vs_dont`, `fig_prior_ratio`, `fig_cate`, `tab_cate`, `tab_significance`, `fig_seed_spread`, `fig_cases` |
| Discussion (2.5 p) | 3 | Agreement with the paper and why our prior fails (prior tests); budget, bins and paper recipe; failure modes (Dont-PFN under confounding, S-/T-learner per graph, worst case); cost and when to use which method | `fig_prior_overview`, `tab_prior_overview`, `tab_budget`, `tab_cost` |
| Conclusion (0.5 p) | | | |

The captions are suggested in each folder's `README.md`. Main figures come from `report/authors/`
(the authors' prior is the main result); `report/ours/` holds our prior and the prior overview.

**Suggested split** (to agree among us):
- **Methodology:** B. B wrote the ms2 code, and L1 asks the code's author to check every statement
  about it.
- **Results:** C (evaluation and figures).
- **Discussion:** A (priors and data, which is where the explanation lies).
- **Everyone:** reads the whole report against `requirements.md` before submitting.

## 6. Code changes in ms2

All changes are on `main` (merged from `b/ms2`).

- **`dopfn/experiment.py`:** `train_apply(method, dataset, ...)` from the sheet. It loads data,
  loads a checkpoint or trains, and returns outcomes and CATEs per test dataset. Methods: `do-pfn`,
  `dont-pfn`, `s-learner`, `t-learner`, `group-means`, `do-pfn-authors` (D10).
- **Data (`dopfn/data/`):**
  - `authors_prior.py`: the authors' prior, rebuilt from `Do-PFN/priors/doscm.py` with their
    unchanged building blocks and the gaps in their released code closed (D14).
  - `prior_source.py`: chooses `source: ours | authors` in a prior config.
  - `prior.py`: new options `assignment: bernoulli | threshold` and extra confounding parents. The
    noise is set in the prior YAMLs (`configs/data/prior_{threshold,noise,threshold_noise}.yaml`).
  - Each dataset also stores the factual treatment of the query rows (`t_in_ob`) for Dont-PFN.
- **Model and training:**
  - Dont-PFN sees ordinary observational query rows, with the factual treatment.
  - Bin borders can ignore extreme tails (`border_tail_quantile`), because a few extreme datasets
    of the authors' prior made the edge bins huge.
  - Training options: `n_rows` (paper Algorithm 1), bf16, activation checkpointing,
    `--max-minutes` to split long runs over jobs.
- **Baselines:** `metalearners.py` (S-/T-learner with any regressor, TabPFN v2 by default, D11);
  `reference.py` (wrapper for the authors' `DoPFNRegressor`).
- **Evaluation:** `metrics.dataset_scores` (normalized MSE of outcome, CATE and ATE).
  `scripts/evaluate_ms2.py` writes per-dataset scores and predictions and resumes after a timeout.
- **Report material:** `scripts/make_ms2_report.py` makes all figures, tables, `setup.json` and the
  per-folder `README.md`. To regenerate everything, run `cluster/ms2_report.sh` on Hydra (command
  in its header).
- **Cluster:** `cluster/hydra.sh` (train, evaluate, pack runs, chain jobs), `cluster/check_runs.py`
  (health check), `cluster/dopfn-tabpfn.def` (container with TabPFN v2).
- **Configs:** `configs/train/` (main, `authors`, `budget/`, `paper/`, `pilot/`, prior tests);
  `configs/eval/` with one config per result folder.
- **Tests:** in `tests/test_*.py`. They check, among other things, that every Do/Dont pair and every
  test config differs only where it should.

Raw results are on Hydra in `~/ml-project/outputs/` (not in git). Everything the report needs is in
`docs/milestones/ms2/report/`.

## 7. Still open

- **Report text** (all of sections 5), then a check against `requirements.md` (S1).
- **Decisions to confirm as a team:** D10 (`train_apply`), D11 (TabPFN v2, hyperparameters to
  justify), D13 (which case studies count as unobserved confounding), and the team split in
  `plan.md`.
- **Before submitting:**
  - the full `pytest` on Hydra on the submitted commit (S2);
  - if report work changes code or material, a pull request into `main`;
  - tag `ms2` and push it (S4);
  - submit the PDF on ISIS (S5).

No further runs are needed for the sheet.
