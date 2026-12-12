# Material for the ms2 report

Created by `python scripts/make_ms2_report.py` from the cluster results. Do not edit by hand.
Errors: normalized MSE (divided by the squared range of the true interventional outcomes).
Per test dataset the error is averaged over the seeds of a method; tables give the median
over datasets with a 95% bootstrap interval of the median, and ± the std over seeds of the
per-seed medians. All numbers rounded to 2 significant digits.

## Key numbers

- Observed Confounder: outcome NMSE Do-PFN 0.009 vs Dont-PFN 0.01 (Do-PFN better on 52% of datasets, p_Holm 0.28)
- Observed Mediator: outcome NMSE Do-PFN 0.012 vs Dont-PFN 0.053 (Do-PFN better on 80% of datasets, p_Holm 9.6e-11)
- Confounder + Mediator: outcome NMSE Do-PFN 0.011 vs Dont-PFN 0.012 (Do-PFN better on 60% of datasets, p_Holm 0.0032)
- Back-Door: outcome NMSE Do-PFN 0.0048 vs Dont-PFN 0.0074 (Do-PFN better on 53% of datasets, p_Holm 0.053)
- Front-Door: outcome NMSE Do-PFN 0.0049 vs Dont-PFN 0.0075 (Do-PFN better on 58% of datasets, p_Holm 8.8e-04)
- Common Effect: outcome NMSE Do-PFN 0.0015 vs Dont-PFN 0.0038 (Do-PFN better on 54% of datasets, p_Holm 4.1e-05)
- Unobserved Confounder: outcome NMSE Do-PFN 0.04 vs Dont-PFN 0.051 (Do-PFN better on 85% of datasets, p_Holm 8.9e-12)
- best case: Observed Mediator #33, CATE NMSE 1.6e-05, 1380 context rows, 82% treated
- median case: Front-Door #6, CATE NMSE 0.0031, 620 context rows, 45% treated
- worst case: Observed Mediator #34, CATE NMSE 15000, 319 context rows, 98% treated
- run do-pfn-s0: 30000 steps, 91.3 min in 1 job(s)
- run do-pfn-s1: 30000 steps, 136.0 min in 2 job(s)
- run do-pfn-s2: 30000 steps, 92.0 min in 1 job(s)
- run do-pfn-s3: 30000 steps, 91.4 min in 1 job(s)
- run do-pfn-s4: 30000 steps, 158.8 min in 2 job(s)
- run dont-pfn-s0: 30000 steps, 93.0 min in 1 job(s)
- run dont-pfn-s1: 30000 steps, 135.0 min in 2 job(s)
- run dont-pfn-s2: 30000 steps, 92.5 min in 1 job(s)
- run dont-pfn-s3: 30000 steps, 93.3 min in 1 job(s)
- run dont-pfn-s4: 30000 steps, 157.5 min in 2 job(s)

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
