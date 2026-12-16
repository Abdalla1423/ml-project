# Material for the ms2 report

Created by `python scripts/make_ms2_report.py` from the cluster results. Do not edit by hand.
Errors: normalized MSE (divided by the squared range of the true interventional outcomes).
Per test dataset the error is averaged over the seeds of a method; tables give the median
over datasets with a 95% bootstrap interval of the median, and ± the std over seeds of the
per-seed medians. All numbers rounded to 2 significant digits.

## Key numbers

- Authors' prior (held out): outcome NMSE Do-PFN 0.0022 vs Dont-PFN 0.007 (Do-PFN better on 82% of datasets, p_Holm 3.4e-26)
- Observed Confounder: outcome NMSE Do-PFN 0.0016 vs Dont-PFN 0.0074 (Do-PFN better on 92% of datasets, p_Holm 1.6e-13)
- Observed Mediator: outcome NMSE Do-PFN 0.01 vs Dont-PFN 0.052 (Do-PFN better on 85% of datasets, p_Holm 1.7e-14)
- Confounder + Mediator: outcome NMSE Do-PFN 0.0018 vs Dont-PFN 0.011 (Do-PFN better on 87% of datasets, p_Holm 5.6e-12)
- Back-Door: outcome NMSE Do-PFN 0.0011 vs Dont-PFN 0.0073 (Do-PFN better on 96% of datasets, p_Holm 1.1e-14)
- Front-Door: outcome NMSE Do-PFN 7.8e-04 vs Dont-PFN 0.0066 (Do-PFN better on 96% of datasets, p_Holm 1.2e-16)
- Common Effect: outcome NMSE Do-PFN 3.2e-04 vs Dont-PFN 9.9e-04 (Do-PFN better on 51% of datasets, p_Holm 0.034)
- Unobserved Confounder: outcome NMSE Do-PFN 0.031 vs Dont-PFN 0.063 (Do-PFN better on 95% of datasets, p_Holm 1.2e-16)
- best case: Observed Mediator #57, CATE NMSE 1.6e-06, 934 context rows, 48% treated
- median case: Common Effect #14, CATE NMSE 5.1e-04, 237 context rows, 55% treated
- worst case: Observed Mediator #34, CATE NMSE 13, 319 context rows, 98% treated
- run do-pfn-s0: 30000 steps, 68.2 min in 1 job(s)
- run do-pfn-s1: 30000 steps, 67.9 min in 1 job(s)
- run do-pfn-s2: 30000 steps, 66.3 min in 1 job(s)
- run do-pfn-s3: 30000 steps, 67.4 min in 1 job(s)
- run do-pfn-s4: 30000 steps, 67.0 min in 1 job(s)
- run dont-pfn-s0: 30000 steps, 68.3 min in 1 job(s)
- run dont-pfn-s1: 30000 steps, 67.9 min in 1 job(s)
- run dont-pfn-s2: 30000 steps, 67.3 min in 1 job(s)
- run dont-pfn-s3: 30000 steps, 66.7 min in 1 job(s)
- run dont-pfn-s4: 30000 steps, 66.3 min in 1 job(s)

## Figures

| File | Suggested caption |
|---|---|
| `fig_do_vs_dont` | Normalized MSE of the predicted interventional outcomes per test dataset (log scale), Do-PFN vs. Dont-PFN, per case study and on held-out prior data (R3). |
| `fig_outcome_all` | The same for all methods; the S-learner's outcome is the paper's TabPFN (v2) baseline. |
| `fig_cate` | Normalized MSE of the CATE (log scale), all methods; Unobserved Confounder is the only case study with a hidden confounder (R4, D13). |
| `fig_seed_spread` | Median outcome error of each training seed (R5). |
| `fig_training` | Validation NLL of all Do-PFN and Dont-PFN runs, each on its own training target. |
| `fig_prior_ratio` | Median per-dataset ratio of the outcome errors Do-PFN / Dont-PFN with 95% interval, per case study, on both priors (below 1: Do-PFN better). |
| `fig_prior_overview` | Median per-dataset ratio Do-PFN / Dont-PFN (outcome error) with 95% interval per case study, for our prior, the prior tests and the authors' prior (below 1: Do-PFN better). |
| `fig_cases` | Best, median and worst case-study dataset of Do-PFN (seed-mean CATE error), with the seed-0 predicted interventional outcomes (R6). |

## Tables

| File | Content |
|---|---|
| `tab_outcome.md/.tex` | Outcome NMSE: median [95% CI] ± seed std (R1, R3). |
| `tab_cate.md/.tex` | CATE NMSE, same format (R4). |
| `tab_ate.md/.tex` | ATE NMSE, same format. |
| `tab_significance.md` | Paired Wilcoxon tests over datasets, Holm-corrected per comparison; ratio A/B, seeds agreeing and the verdict of the 'holds' rule (R5, G3). |
| `tab_prior_overview.md` | Do-PFN vs. Dont-PFN per case study and prior: verdict of the 'holds' rule and median ratio, outcome and CATE; counts Do / no clear difference / Dont. |
| `tab_budget.md` | Budget and size runs (seed 0): Do-PFN errors and Do/Dont ratio (Methodology). |
| `tab_cost.md` | Training and inference cost (discussion). |
| `setup.json` | Setup numbers from configs, checkpoints and logs (L1). |
