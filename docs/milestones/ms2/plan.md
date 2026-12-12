# Milestone 2 plan

## Current state (read first; updated 2026-12-12)

Frame (sheet): reproduce two results of the paper **at small scale, building on the ms1
prototype**; what counts is whether the qualitative findings hold and how sure we are. Differences
from the paper are explained in the report, not removed at any cost.

**Result runs (decision D15).** The ms1 model (1.1M parameters, `configs/train/do_pfn.yaml`),
Do-PFN and Dont-PFN, 30000 steps, seeds 0-4, on our prior and on the authors' prior
(`*_authors.yaml`). Evaluated with `configs/eval/ms2.yaml` / `ms2_authors.yaml` on CPU nodes.
Baselines (S-/T-learner with TabPFN v2, group means, the authors' model): `configs/eval/ms2.yaml`,
on the authors' prior test set `ms2_baselines_prior_authors.yaml`.

**Evidence for the Methodology section only (seed 0):** 4000-step pilots (below), 100k steps
(1.1M, Do-PFN **and Dont-PFN**, added 2026-12-10 because the finding is the comparison, not
Do-PFN's error alone) and 7.35M parameters at 30k steps (bf16, Do-PFN and Dont-PFN), both priors
(`configs/train/budget/`). Question they answer: would more steps or a bigger model change the
qualitative findings? Not used for the main tables.

**Dropped:** large-model result runs, learning-rate / warmup sweeps.

**Second step: paper recipe** (agreed 2026-12-10). Our 7.35M model with the authors' training
recipe from their checkpoint (`configs/train/paper/{do,dont}_pfn.yaml`): 262144 steps, 4 datasets
of 2200 rows per step (query rows = 2200 - context rows, paper Algorithm 1, `train.n_rows`), lr
8.5e-5, warmup 32768 steps, cosine to 0, 100 bins, bf16, authors' prior. Do-PFN and Dont-PFN, seed
0. What it answers: does Do vs. Dont hold at the paper's budget, and how much of the gap to the
authors' model is budget and recipe? Not copied (pipeline not released): their tokens (one per row
group, ours one per cell), feature rotation, quantization; the prior is our reconstruction
(`docs/paper-notes.md`). Order: 20-minute timing test (`paper-timing/do-pfn-s0`), then both runs
if one run takes at most about 2 days; finished by 12-16 at the latest.
Result (2026-12-11, `outputs/eval/paper`): Do beats Dont on every test set (median outcome ratio
0.30-0.76 on the case studies); Do-PFN's error about half of the 30k run, still above the authors'
model on most case studies.

**Test: hard treatment assignment** (agreed 2026-12-11 after the joint review). Results: G1 and
G2 hold on the authors' prior, G1 does not hold on ours, and neither 100k steps nor 7.35M
parameters change that. Hypothesis ("What we know" 3 below): our prior assigns the treatment softly
(Bernoulli with probability sigmoid(logit), overlap everywhere), so observational and
interventional data hardly differ; the authors' prior cuts a continuous cause at a threshold (no
overlap given the parents of t), as the case studies do. Test: our prior with only this one change
(`configs/data/prior_threshold.yaml`, `assignment: threshold`: t = 1[logit > c], c a random context
unit's logit, as the authors' rule `extreme`), Do-PFN and Dont-PFN, 30k steps, seeds 0-4, configs
identical to the result runs except `data` (`configs/train/{do,dont}_pfn_threshold.yaml`,
`tests/test_training.py`), evaluated on the seven case studies (`configs/eval/ms2_threshold.yaml`),
same analysis (holds rule). Reading: if Do-PFN now beats Dont-PFN on the confounder case studies,
the assignment explains most of the gap between the priors; if not, the remaining differences
(mechanisms, noise, graph; `docs/paper-notes.md`) do. Side effect to state: the threshold also
spreads the treated share across datasets (10-90% quantiles 0.11-0.89 vs. 0.45-0.56), as in the
authors' prior.
Result (2026-12-11, `docs/milestones/ms2/report/threshold/`): Dont-PFN no longer wins anywhere;
Do-PFN wins on Observed Mediator, Common Effect and Unobserved Confounder, no clear difference on the
other four. The assignment explains part of the gap between the priors, not all of it.
**Second prior test: the authors' noise** (queued 2026-12-11). The threshold prior plus the authors'
noise levels (`configs/data/prior_threshold_noise.yaml`: root std U[1, 3], non-root std
Exponential(rate 20), mean 0.05 as their 0.3 * Beta(1, 5); ours is about 4x larger), all else as the
first test (`configs/train/{do,dont}_pfn_threshold_noise.yaml`, eval `ms2_threshold_noise.yaml`).
Reading: Do now winning on more case studies means the noise explains much of the rest.
Result (2026-12-12, `docs/milestones/ms2/report/threshold-noise/`): Do-PFN beats Dont-PFN on all
seven case studies (outcome and CATE, 5/5 seeds). Assignment plus noise explain the gap in G1.
**Third prior test: noise only** (queued 2026-12-12). Our prior with only the authors' noise
(`configs/data/prior_noise.yaml`, soft assignment kept); completes the 2x2 design assignment x noise.
Reading: if Do wins on most case studies, the noise alone explains the gap; if not, both are needed.
Result (2026-12-12, `docs/milestones/ms2/report/noise/`): 3 of 7 for Do, Dont nowhere, the same as
the assignment alone. Both changes are needed; together they give 7 of 7
(`report/ours/tab_prior_overview.md`).

**Bin test** (agreed 2026-12-11). The 7.35M model at 30k steps (100 bins) shows a smaller Do/Dont
gap than the 1.1M model (1000 bins); its validation NLL is better but its point predictions are 5x
worse (status.md log). Test: the same Do and Dont runs with 1000 bins, nothing else changed
(`configs/train/budget/authors_large_30k_1000bins*.yaml`). Gap back: the bins were the cause.
Gap still small: the model is likely undertrained. The 100k-step version with 1000 bins runs in
parallel (`authors_large_100k_1000bins*.yaml`, only `steps` changed), so both answers come the same day.
Result 30k (2026-12-11): the bins were the cause; with 1000 bins Do-PFN's error drops 5-15x and the
Do/Dont gap is back (status.md log).
Follow-up (queued 2026-12-11): the paper recipe again with 1000 bins, nothing else changed
(`configs/train/paper/{do,dont}_pfn_1000bins.yaml`, eval `configs/eval/paper_1000bins.yaml`), since
the paper-recipe run had the same 100 bins.
Result 100k (2026-12-12): Do-PFN's CATE error at or below the authors' model on every case study
(seed 0); Do beats Dont everywhere.
Result paper recipe with 1000 bins (2026-12-12): CATE error at or below the authors' model on every
case study, about the same as 100k; Do beats Dont on six case studies, Common Effect no difference
(as the authors' model). The first paper-recipe run's gap to the authors' model was the bins.

### Analysis plan (agreed 2026-12-10)

Main result: the authors' prior. Second result: our (ms1) prior, used to argue that the prior is
the reason the finding does not hold for the ms1 prototype (same model, budget and seeds; only the
prior differs). Budget, size and paper-recipe runs go to Methodology / Discussion.

- **Unit:** one test dataset (100 per case study, 256 per prior test set). A method's error on a
  dataset is the mean over its seeds (Do/Dont: 5 training seeds; S-/T-learner: 3 TabPFN seeds).
- **G1 / R3:** outcome NMSE per case study; box plots of Do-PFN, Dont-PFN, S-learner (= the
  paper's TabPFN v2 baseline), group means, the authors' model as reference.
- **G2 / R4:** CATE NMSE per case study, all methods; the six case studies without a hidden
  confounder grouped apart from Unobserved Confounder (D13).
- **Numbers per comparison:** median [95% bootstrap CI] ± seed std; share of datasets where Do-PFN
  is better; median per-dataset ratio with a 95% bootstrap interval. Paired Wilcoxon over datasets,
  Holm over the datasets of one comparison (seven case studies and the prior test set; D12).
- **"Holds" rule (fixed before all seeds are in):** a difference counts if p_Holm < 0.01 and the
  same direction holds in at least 4 of 5 seeds (the test run per seed). "No difference" (Common
  Effect) is reported as the ratio with its 95% interval, not as p > 0.05.
- **Both priors at a glance:** one figure with the Do/Dont ratio per case study, our prior next to
  the authors' prior.
- **Budget and size:** Do/Dont ratio and Do-PFN error at 4k / 30k / 100k steps and 1.1M vs. 7.35M
  (seed 0); plus the paper-recipe pair. Question: does any of them change the qualitative finding?
- **R6:** best, median and worst case-study datasets of Do-PFN (authors' prior, seed-mean CATE
  NMSE); for the worst: case study, context rows, treated share, what the predictions show.
- **Cost:** training minutes from the logs; inference time of every method on the same GPU (small
  timing job), plus the evaluation times on CPU nodes with the hardware named.

Older sections below are kept as the record of how we got here (expectations and rules written
before the pilot, pilot results, bugs found); where they conflict with this section, this section
holds.

## Team split (proposal, to be agreed by the team)

ms2 needs little new code, but 9 of 10 points are for the report (and in ms1 the lost points were all
in the report). Proposal:

- **B (all code).** Dont-PFN, `train_apply`, S- and T-learner with TabPFN (v2), wrapper for the
  authors' `DoPFNRegressor`, multi-seed training on the cluster, ms2 evaluation (per-dataset scores,
  plots, significance tests, best/median/worst cases, timing), generated report material.
  For ms2 this includes changes in A's modules (`dopfn.data`) and C's modules (`dopfn.baselines`,
  `dopfn.evaluation`, `dopfn.viz`). A and C review those changes in the pull requests.
- **A and C (report).** Methodology, results and discussion, built on the generated material.
  Section owners to be agreed.
- **Everyone.** The person who wrote a piece of code checks every report statement about it
  (requirement L1).

Once agreed, set the status of this section to "agreed" with the date. Personal working plans live
in each person's `CLAUDE.local.md` (not in the repo).

## Order of work and dependencies

1. **Check on the cluster first** (blocks everything with TabPFN): TabPFN (v2) installable and its
   weights downloadable (D11); the authors' Do-PFN weights (`Do-PFN/artifacts/`, not in git) placed
   on the cluster; Common Effect converted (it is in `/home/space/datasets/dopfn_case_studies`).
2. **Start training early** (longest step): Do-PFN and Dont-PFN with identical configs except
   `train.target`, several seeds each (D12). One ms1 run took 92 min on one GPU, so e.g. 5 seeds × 2
   models ≈ 15 GPU hours, in jobs that fit the 2 h `gpu-teaching-2h` limit.
3. In parallel: S- and T-learner, `DoPFNRegressor` wrapper, `train_apply` (D10), Common Effect in
   the evaluation config.
4. ms2 evaluation on all seven case studies (and held-out prior data): per-dataset scores for every
   method and seed, timing of training and inference.
5. Report material: box/violin plots, tables with uncertainty and rounded numbers, significance
   tests, best/median/worst cases, a generated setup sheet with all numbers the report quotes (L1).
6. Report (A and C), then review against `requirements.md` and submission.

The report can start before step 5 is done: Methodology (methods, setup, hyperparameters) only
needs the configs.

## Open decisions for ms2

D10 (`train_apply` location and return format), D11 (TabPFN version and weights on the cluster),
D12 (seeds and significance test). See `docs/decisions.md`. The ms1 decisions D1–D6, D8, D9 are
implemented as proposed but still marked OPEN.

## Run plan after the prior analysis (2026-12-10; superseded by "Current state" above, kept as record)

Background: `docs/paper-notes.md`, section "The authors' prior vs. ours"; decision D14.

### What we know

1. **First pilot (4000 steps, seed 0, median NMSE on the ms2 test data).** More confounding in our
   prior (`confounder_prob` 0.8) hardly changes Do-PFN (CATE on Observed Confounder 0.022 -> 0.017,
   other cases about equal). On the test set of our own prior our Do-PFN is about as good as the
   authors' model (outcome 0.019 vs. 0.021); on the case studies it is 10-100x worse (CATE on
   Back-Door 0.026 vs. 0.00007). So the gap is the SCM family of the case studies, not capacity.
2. **Our Dont-PFN is trained wrongly (bug, found 2026-12-10).** With `train.target: observational`
   the query rows keep the random intervention treatment `t_in` (`prior.py:239`) while the target is
   the factual outcome `y_in_ob`, which arose under the factual treatment (`adapter.py:72`). The model
   learns that the treatment column carries no information. The paper's Dont-PFN predicts
   $p(y^{ob} \mid x^{ob}, D_{ob})$: query rows are ordinary observational rows with their factual
   treatment. All Dont-PFN runs so far (main s0-s2, pilot) are invalid; Do-PFN runs are not affected.
3. **Why the paper finds Do-PFN >> Dont-PFN even with an observed confounder.** In the case studies
   $t$ is a threshold of $f(x_1) + \epsilon_t$ with tiny noise ($\sigma_\epsilon \approx 0.05$ vs.
   $\sigma_{x_1}$ of 1-3), so $t$ is almost a deterministic function of $x_1$: at a given $x_1$ only
   one treatment level is ever observed (no overlap). A regression on observational data (Dont-PFN,
   S-learner) must extrapolate to the other level; Do-PFN learns from its prior what the outcome under
   the unobserved level looks like. Our prior assigns the treatment softly (99% of rows have a
   propensity in [0.1, 0.9]), so it never teaches this. The authors' prior does (threshold
   binarization).
4. **Cost.** 1.1M model: 4000 steps in about 21 min, 30000 steps in 1.5-2.7 h depending on the GPU.
   7.35M model: not measured yet (estimate 4-8x per step).

### Step 1: code (local, no cluster), about 3-4 h

1. **Fix Dont-PFN.** Keep the factual treatment of the query rows in every sample (prior and case
   studies); with `target: observational` the query rows get the factual treatment and the factual
   outcome. Tests: Dont-PFN query treatment = factual treatment, Do-PFN query treatment = `t_in`;
   `y_in_ob` equals $y_1$ where the factual treatment is 1 and $y_0$ where it is 0; covariates
   identical for both models (I6).
2. **The authors' prior as a second prior source** (D14 option b): the steps of
   `Do-PFN/priors/doscm.py` (`get_batch`) with the authors' unchanged building blocks (done:
   `dopfn.data.authors_prior`; `get_batch` itself does not run as released), one SCM
   per dataset, explicit seeds for numpy / random / torch per dataset, gaps closed as in the paper
   notes (threshold rule `extreme`, Gaussian noise, $0.3 \cdot \mathrm{Beta}(1,5)$, factual query
   covariates). Query rows are fresh units; both potential outcomes for the CATE; factual treatment
   and outcome for Dont-PFN. Selected by the `data:` path of the training config
   (`configs/data/prior_authors.yaml`). Tests as for our prior, plus graph statistics close to the
   analysis (about 57% confounded, about a third of those hidden) and a check that the data
   generation keeps up with training (6 workers).
3. Evaluation: add the held-out test set of the authors' prior as a dataset (`prior_authors`).
4. Training sizes stay as in `configs/train/do_pfn.yaml` (50-1000 context rows, 200 queries) in
   every arm, so the pilot compares priors and model sizes at equal cost.

### Step 2: pilot, 4000 steps, seed 0, about 3 h on the cluster

| Run | Prior | Model | Slot | Time (est.) |
|---|---|---|---|---|
| P1 Do-PFN | ours | 1.1M | exists (`pilot-base/do-pfn-s0`, valid) | 0 |
| P2 Do-PFN | authors | 1.1M | 2h | 20-30 min |
| P3 Dont-PFN (fixed) | ours | 1.1M | 2h | 20 min |
| P4 Dont-PFN (fixed) | authors | 1.1M | 2h, after P2 | 20-30 min |
| P5 Do-PFN | ours | 7.35M | 5h, one piece | 1.5-3 h |
| P6 Do-PFN | authors | 7.35M | 5h, one piece | 1.5-3 h |

Each run is evaluated on the seven case studies (all 100 datasets) and both prior test sets, chained
after its training. The pilot measures the step time of the 7.35M model, which sets the budget of
step 3.

### Expectations (written before the pilot)

- **E1 (prior).** On the authors' prior, Do-PFN's case-study errors drop clearly (several times),
  without reaching the authors' model (4000 vs. 262k steps).
- **E2 (Do vs. Dont, sheet G1).** On the authors' prior, Do-PFN beats the fixed Dont-PFN clearly on
  the six case studies with a link between treatment and covariates (no overlap, mediators, hidden
  confounder) and is about equal on Common Effect, as in the paper. On our prior the gap is small
  (soft treatment assignment, see "What we know" 3).
- **E3 (size).** At 4000 steps the 7.35M model is at most slightly better; a larger model needs more
  steps. The pilot only shows whether it learns faster per step and what a step costs.

### Decision rules (fixed before the pilot)

Primary metric: CATE NMSE (sheet G2); secondary: outcome NMSE. "A clearly better than B": on the
700 case-study datasets (seed 0), the paired Wilcoxon signed-rank test gives p < 0.01 **and** the
median of the per-dataset ratio A/B is at most 0.8, **and** A's outcome NMSE is not worse (median
ratio at most 1.1).

1. **Prior:** the authors' prior if P2 is clearly better than P1, else ours.
2. **Size:** 7.35M if the 7.35M run on the chosen prior is clearly better than the 1.1M run, else
   1.1M. If 7.35M wins, also compare the validation curves: still falling steeply at 4000 steps means
   more steps pay off.
3. **Steps and seeds:** 1.1M: 30000 steps (ms1 curve: still slowly improving, 1.5-2.7 h per run),
   5 seeds (D12). 7.35M: as many steps as fit into about 1.5 days of cluster time for all runs, from
   the measured step time; 3 seeds if one run takes more than 8 h, else 5.
4. **Our prior wins (rule 1 fails):** the Do-PFN runs s0-s4 stay valid (finish s0, s3, s4); only
   Dont-PFN s0-s4 are retrained with the fix. The report explains why our prior does not show the
   paper's effect (paper notes, "What we know" 3).

The rules are applied to seed 0 only; the main runs then give seeds and significance for the report
(D12).

### Step 3: main runs (after the decision)

| Outcome | Runs | Cluster time (est.) |
|---|---|---|
| our prior, 1.1M | finish Do s0, s3, s4; Dont s0-s4 (fixed) | 4-6 h |
| authors' prior, 1.1M | Do + Dont, 5 seeds, 30000 steps | 6-10 h |
| authors' prior (or ours), 7.35M | Do + Dont, 3-5 seeds, steps from the pilot | 1-2 days |

Slots per user: 2h x2, 5h x2, 2d x1, 7d x1. Long runs go on 5h/2d/7d (one piece), the rest on 2h
with resume chains (`DOPFN_AFTER`). Each evaluation is chained after its training.

### Step 4: evaluation and report material

All methods (Do, Dont, S- and T-learner, group means, authors' Do-PFN) on the seven case studies and
the prior test set of the chosen prior (`evaluate_ms2.py`), then `make_ms2_report.py`. The S-/T-learner
evaluation of the case studies does not depend on the decision and can run now; the prior test set
part is redone if the prior changes. About 1-2 h.

### Cluster housekeeping (after approval)

- Cancel the invalid Dont-PFN jobs: `dont-pfn-s2` (running, 7d), the held `dont-pfn-s0`
  continuation, `dont-pfn-s3`, `dont-pfn-s4`, and the held main evaluation (resubmitted after step 3).
- Keep `do-pfn-s0` continuation, `do-pfn-s3`, `do-pfn-s4` on hold until the decision.
- Release the S-/T-learner evaluation now.

### Risks

- The authors' prior code may be slow (Python loops); if data generation cannot keep up, sample in
  more worker processes or cache datasets.
- Gaps in the authors' code (paper notes) mean "the authors' prior" is our closest reconstruction,
  not their exact training data. The report says so.
- 4000-step pilots favour fast learners; the decision on size is therefore conservative.

## Pilot result and budget runs (2026-12-10)

### Pilot result (4000 steps, seed 0, 700 case-study datasets)

- **Prior (rule 1):** the authors' prior is not "clearly better" by the fixed rule (Do-PFN, authors'
  prior vs. ours: median CATE ratio 0.84, Wilcoxon p = 0.04). Mixed per case: 5-6x lower error on
  Back-Door and Front-Door, 2-3x higher on Observed Mediator and Unobserved Confounder.
- **Do vs. Dont:** only the authors' prior reproduces the paper's result (Do-PFN better on all seven
  case studies, median ratio 0.04, p ~ 1e-96). On our prior the fixed Dont-PFN is better than
  Do-PFN (ratio 1.6).
- **More confounding in our prior** (`confounder_prob` 0.8): no effect (ratio 1.03, p = 0.7).
- Decision (team): main runs on **both** priors, both sizes, Do and Dont. The report states that
  the fixed rule picked our prior and why both are shown.

### Re-check of the training setup

1. **Learning-rate decay.** The schedule is linear warmup, then cosine decay to 0 at the last step
   (`loop.py`, `_lr_factor`). The flat end of the 30k validation curves (25k-30k: -0.0005) is where
   the learning rate falls from 2e-5 to 0; it does not show saturation. While the learning rate was
   high the loss still fell by about 0.002 per 1000 steps. Only finished runs of different lengths
   show what more steps bring. First evidence on the case studies (our prior, Do-PFN, median CATE
   NMSE): 4k (seed 0) vs. 30k (seed 1): prior test set 0.0009 -> 0.0006, Observed Confounder
   0.022 -> 0.014, Observed Mediator 0.0013 -> 0.0007.
2. **Context size.** We train with 50-1000 context rows; 30-50% of the case-study datasets have
   more (up to 1750). Checked: errors do not rise above 1000 rows (median CATE NMSE, >1000 vs.
   501-1000: ratio 0.64-0.80 for our models, 0.60 for the authors' model trained on 2200 rows).
   Kept at 1000 (memory, time).
3. **Learning rate.** Authors: 8.5e-5 at batch 4; linearly scaled to batch 16: 3.4e-4. Our 3e-4
   fits; no sweep.
4. **Mixed precision.** The authors trained in mixed precision (`train_mixed_precision`); we used
   float32. New option `train.mixed_precision` (bf16 autocast). Checked against the float32 pilots
   of the 7.35M model (speed, memory, errors) before it is used.
5. **Memory.** The 7.35M model on our prior (up to ~30 columns) does not fit into 80 GB in float32;
   `train.activation_checkpointing` (same gradients, about a third slower) or bf16.
6. **For the report:** the small model has 1000 output bins, the large one 100 (authors), so the
   size comparison also changes the bins. The authors' prior has extreme outliers in its validation
   set (mean errors in the hundreds, medians fine): report medians and distributions.

### Budget runs (Do-PFN, seed 0)

| Size | Budgets | New runs |
|---|---|---|
| 1.1M | 4k (pilot), 30k (main runs, 5 seeds), 100k (new) | `configs/train/budget/*_small_100k.yaml`, both priors |
| 7.35M | 4k (pilot), 30k (new, after the bf16 check) | both priors |

The 30k seeds give the spread between seeds. Guideline (not a strict cut-off): a longer budget is
worth it if it lowers the median case-study CATE error clearly (about 20% or more) and by more than
the seed spread, on most case studies. We look at the results together before the main runs; the
deadline sets how far the main runs can go (large model: 3 seeds before fewer steps).

### Bin borders on the authors' prior (bug, found 2026-12-10)

The 7.35M pilot on the authors' prior had a median case-study CATE NMSE of 1-9 with an excellent
validation NLL. Cause: 2 of the 1000 prior datasets that place the bin borders have targets beyond
100 standard deviations (max 2399), so the edge bins spanned [-1240, -2.8] and [4.2, 3610] (with the
0.5 x range margin of `make_borders`). The predicted mean uses bin midpoints; a little edge-bin mass
moved predictions by several standard deviations, while the NLL hardly noticed. Fix:
`train.border_tail_quantile: 1e-4` for every run on the authors' prior (outer range from the
0.01%/99.99% quantiles: edges [-29, 50]; the authors' checkpoint: [-56, 256]). Our prior (targets
within +-6) is unaffected. **All 4000-step pilots on the authors' prior (Do and Dont, both sizes)
used the faulty borders**; their numbers, including the Do vs. Dont gap, are only indicative. The
main runs use the fix. Check run: `pilot-authors-large-robust` (7.35M, bf16, 4000 steps).

### Monitoring

`cluster/check_runs.py` runs every 5 minutes: errors (failed jobs, NaN loss, stuck jobs) are fixed
when cause and fix are clear; warning signs (rising validation NLL, evaluations with median NMSE
above 0.5 or one seed 3x worse than the others, idle slots) are looked into and reported; finished
runs and evaluations are noted in `outputs/health/notes.log`. A run counts as done only once its
evaluation has passed this check.

How findings are handled:
- **Repair** (broken code or cluster setup, clear fix, does not change what is measured: crashes,
  out of memory, wrong paths): fixed right away, reported afterwards.
- **Method fix** (changes model, training, data or evaluation, e.g. the bin borders above): fixed
  right away when cause and fix are clear, and reported at once with the reason, so it can go into
  the report; proposed first when the fix is a judgement call.
- **Observation**: noted, no action.
