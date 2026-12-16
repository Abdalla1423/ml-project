# Material for the ms2 report

Created by `python scripts/make_ms2_report.py` from the cluster results. Do not edit by hand.
Errors: normalized MSE (divided by the squared range of the true interventional outcomes).
Per test dataset the error is averaged over the seeds of a method; tables give the median
over datasets with a 95% bootstrap interval of the median, and ± the std over seeds of the
per-seed medians. All numbers rounded to 2 significant digits.

## Key numbers

- Prior (held out): outcome NMSE Do-PFN 0.018 vs Dont-PFN 0.02 (Do-PFN better on 68% of datasets, p_Holm 3.5e-13)
- Observed Confounder: outcome NMSE Do-PFN 0.019 vs Dont-PFN 0.0076 (Do-PFN better on 24% of datasets, p_Holm 1.0e-04)
- Observed Mediator: outcome NMSE Do-PFN 0.018 vs Dont-PFN 0.047 (Do-PFN better on 76% of datasets, p_Holm 3.6e-07)
- Confounder + Mediator: outcome NMSE Do-PFN 0.029 vs Dont-PFN 0.012 (Do-PFN better on 35% of datasets, p_Holm 0.0017)
- Back-Door: outcome NMSE Do-PFN 0.031 vs Dont-PFN 0.0072 (Do-PFN better on 30% of datasets, p_Holm 2.4e-05)
- Front-Door: outcome NMSE Do-PFN 0.022 vs Dont-PFN 0.0058 (Do-PFN better on 32% of datasets, p_Holm 6.7e-04)
- Common Effect: outcome NMSE Do-PFN 0.0031 vs Dont-PFN 0.0031 (Do-PFN better on 44% of datasets, p_Holm 0.73)
- Unobserved Confounder: outcome NMSE Do-PFN 0.047 vs Dont-PFN 0.055 (Do-PFN better on 57% of datasets, p_Holm 0.026)
- best case: Common Effect #90, CATE NMSE 2.3e-05, 275 context rows, 43% treated
- median case: Front-Door #36, CATE NMSE 0.012, 842 context rows, 88% treated
- worst case: Observed Mediator #34, CATE NMSE 1200, 319 context rows, 98% treated
- prior overview, our prior: Do better / no clear difference / Dont better on 1 / 3 / 3 case studies (outcome)
- prior overview, + hard assignment: Do better / no clear difference / Dont better on 3 / 4 / 0 case studies (outcome)
- prior overview, + authors' noise: Do better / no clear difference / Dont better on 3 / 4 / 0 case studies (outcome)
- prior overview, + both: Do better / no clear difference / Dont better on 7 / 0 / 0 case studies (outcome)
- prior overview, authors' prior: Do better / no clear difference / Dont better on 6 / 1 / 0 case studies (outcome)
- run do-pfn-s0: 30000 steps, 136.2 min in 2 job(s)
- run do-pfn-s1: 30000 steps, 90.9 min in 1 job(s)
- run do-pfn-s2: 30000 steps, 93.4 min in 1 job(s)
- run do-pfn-s3: 30000 steps, 93.8 min in 1 job(s)
- run do-pfn-s4: 30000 steps, 93.1 min in 1 job(s)
- run dont-pfn-s0: 30000 steps, 92.5 min in 1 job(s)
- run dont-pfn-s1: 30000 steps, 91.1 min in 1 job(s)
- run dont-pfn-s2: 30000 steps, 92.4 min in 1 job(s)
- run dont-pfn-s3: 30000 steps, 92.7 min in 1 job(s)
- run dont-pfn-s4: 30000 steps, 91.2 min in 1 job(s)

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
