# Milestone 2 plan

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
