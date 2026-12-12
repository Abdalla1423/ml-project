| Run | Dataset | Do-PFN outcome | Do-PFN CATE | Do/Dont outcome ratio [95% CI] | Do better on | p |
|---|---|---|---|---|---|---|
| 1.1M 30k (5 seeds) | Authors' prior (held out) | 0.0022 | 5.3e-04 | 0.74 [0.63, 0.85] | 82% | 4.3e-27 |
| 1.1M 30k (5 seeds) | Observed Confounder | 0.0016 | 7.3e-04 | 0.25 [0.17, 0.35] | 92% | 5.5e-14 |
| 1.1M 30k (5 seeds) | Observed Mediator | 0.01 | 5.1e-04 | 0.33 [0.17, 0.81] | 85% | 4.2e-15 |
| 1.1M 30k (5 seeds) | Confounder + Mediator | 0.0018 | 7.0e-04 | 0.19 [0.11, 0.35] | 87% | 2.8e-12 |
| 1.1M 30k (5 seeds) | Back-Door | 0.0011 | 2.4e-04 | 0.24 [0.12, 0.39] | 96% | 2.3e-15 |
| 1.1M 30k (5 seeds) | Front-Door | 7.8e-04 | 2.6e-04 | 0.18 [0.13, 0.29] | 96% | 1.7e-17 |
| 1.1M 30k (5 seeds) | Common Effect | 3.2e-04 | 5.3e-05 | 1 [0.99, 1] | 51% | 0.034 |
| 1.1M 30k (5 seeds) | Unobserved Confounder | 0.031 | 0.01 | 0.58 [0.55, 0.67] | 95% | 1.8e-17 |
| 1.1M 100k | Prior (held out) | 0.019 | 0.0013 | 1 [1, 1] | 58% | 1.9e-04 |
| 1.1M 100k | Authors' prior (held out) | 0.0021 | 2.8e-04 | 0.67 [0.53, 0.78] | 80% | 3.4e-25 |
| 1.1M 100k | Observed Confounder | 9.4e-04 | 1.9e-04 | 0.24 [0.13, 0.44] | 88% | 5.3e-12 |
| 1.1M 100k | Observed Mediator | 0.01 | 2.8e-04 | 0.7 [0.3, 0.9] | 79% | 2.6e-12 |
| 1.1M 100k | Confounder + Mediator | 8.6e-04 | 3.2e-04 | 0.18 [0.085, 0.28] | 85% | 2.1e-09 |
| 1.1M 100k | Back-Door | 8.1e-04 | 9.0e-05 | 0.18 [0.11, 0.37] | 90% | 6.1e-14 |
| 1.1M 100k | Front-Door | 4.8e-04 | 9.0e-05 | 0.18 [0.099, 0.24] | 92% | 9.3e-16 |
| 1.1M 100k | Common Effect | 3.0e-04 | 2.1e-05 | 1 [0.98, 1] | 50% | 0.14 |
| 1.1M 100k | Unobserved Confounder | 0.028 | 0.0068 | 0.51 [0.46, 0.59] | 92% | 6.3e-17 |
| 7.35M 30k | Prior (held out) | 0.02 | 0.0014 | 0.96 [0.94, 0.97] | 82% | 3.0e-20 |
| 7.35M 30k | Authors' prior (held out) | 0.016 | 0.0014 | 0.9 [0.82, 0.98] | 61% | 0.016 |
| 7.35M 30k | Observed Confounder | 0.015 | 0.0041 | 0.87 [0.68, 0.99] | 60% | 0.61 |
| 7.35M 30k | Observed Mediator | 0.018 | 5.5e-04 | 0.73 [0.54, 0.92] | 76% | 2.2e-05 |
| 7.35M 30k | Confounder + Mediator | 0.0085 | 0.0038 | 0.43 [0.26, 0.73] | 70% | 0.045 |
| 7.35M 30k | Back-Door | 0.006 | 3.4e-04 | 0.59 [0.42, 0.86] | 66% | 0.2 |
| 7.35M 30k | Front-Door | 0.0065 | 2.9e-04 | 0.7 [0.26, 0.93] | 64% | 0.82 |
| 7.35M 30k | Common Effect | 0.0041 | 8.5e-04 | 0.81 [0.57, 0.98] | 63% | 0.27 |
| 7.35M 30k | Unobserved Confounder | 0.041 | 0.0097 | 0.43 [0.38, 0.55] | 88% | 2.4e-13 |
| 7.35M 30k, 1000 bins | Prior (held out) | 0.019 | 0.0012 | 1 [0.99, 1] | 59% | 2.1e-05 |
| 7.35M 30k, 1000 bins | Authors' prior (held out) | 0.0021 | 2.1e-04 | 0.83 [0.7, 0.9] | 75% | 1.9e-24 |
| 7.35M 30k, 1000 bins | Observed Confounder | 9.4e-04 | 2.1e-04 | 0.49 [0.28, 0.69] | 84% | 3.3e-10 |
| 7.35M 30k, 1000 bins | Observed Mediator | 0.0099 | 3.0e-04 | 0.67 [0.39, 0.87] | 83% | 2.3e-13 |
| 7.35M 30k, 1000 bins | Confounder + Mediator | 7.1e-04 | 2.6e-04 | 0.25 [0.15, 0.48] | 85% | 8.6e-10 |
| 7.35M 30k, 1000 bins | Back-Door | 9.1e-04 | 6.4e-05 | 0.59 [0.33, 0.7] | 86% | 1.1e-10 |
| 7.35M 30k, 1000 bins | Front-Door | 4.6e-04 | 7.6e-05 | 0.37 [0.21, 0.54] | 92% | 7.2e-15 |
| 7.35M 30k, 1000 bins | Common Effect | 2.9e-04 | 1.9e-05 | 1 [0.98, 1] | 54% | 0.02 |
| 7.35M 30k, 1000 bins | Unobserved Confounder | 0.028 | 0.0061 | 0.51 [0.43, 0.58] | 98% | 1.5e-17 |
| 7.35M 100k, 1000 bins | Prior (held out) | 0.018 | 9.5e-04 | 0.99 [0.98, 0.99] | 76% | 1.7e-19 |
| 7.35M 100k, 1000 bins | Authors' prior (held out) | 0.002 | 1.5e-04 | 0.59 [0.48, 0.72] | 88% | 6.1e-32 |
| 7.35M 100k, 1000 bins | Observed Confounder | 6.9e-04 | 9.0e-05 | 0.28 [0.1, 0.37] | 93% | 1.3e-13 |
| 7.35M 100k, 1000 bins | Observed Mediator | 0.0097 | 1.7e-04 | 0.53 [0.27, 0.83] | 84% | 4.2e-14 |
| 7.35M 100k, 1000 bins | Confounder + Mediator | 6.6e-04 | 1.4e-04 | 0.27 [0.087, 0.4] | 85% | 8.6e-10 |
| 7.35M 100k, 1000 bins | Back-Door | 6.4e-04 | 5.4e-05 | 0.28 [0.14, 0.38] | 96% | 8.3e-16 |
| 7.35M 100k, 1000 bins | Front-Door | 3.8e-04 | 3.5e-05 | 0.25 [0.11, 0.37] | 96% | 1.7e-17 |
| 7.35M 100k, 1000 bins | Common Effect | 2.5e-04 | 1.2e-05 | 0.88 [0.78, 0.97] | 80% | 4.9e-07 |
| 7.35M 100k, 1000 bins | Unobserved Confounder | 0.025 | 0.0046 | 0.42 [0.37, 0.51] | 93% | 4.2e-17 |
| 7.35M paper recipe (262k) | Prior (held out) | 0.019 | 0.0011 | 0.94 [0.93, 0.96] | 86% | 2.3e-30 |
| 7.35M paper recipe (262k) | Authors' prior (held out) | 0.0081 | 7.9e-04 | 0.58 [0.49, 0.71] | 85% | 1.0e-25 |
| 7.35M paper recipe (262k) | Observed Confounder | 0.0069 | 0.0015 | 0.39 [0.24, 0.61] | 82% | 3.5e-08 |
| 7.35M paper recipe (262k) | Observed Mediator | 0.016 | 2.6e-04 | 0.76 [0.47, 0.9] | 77% | 1.1e-05 |
| 7.35M paper recipe (262k) | Confounder + Mediator | 0.0075 | 0.0015 | 0.3 [0.2, 0.54] | 80% | 2.0e-08 |
| 7.35M paper recipe (262k) | Back-Door | 0.003 | 1.4e-04 | 0.35 [0.22, 0.54] | 87% | 5.1e-12 |
| 7.35M paper recipe (262k) | Front-Door | 0.0051 | 2.6e-04 | 0.38 [0.21, 0.5] | 86% | 4.9e-11 |
| 7.35M paper recipe (262k) | Common Effect | 0.0025 | 5.0e-04 | 0.5 [0.36, 0.68] | 83% | 1.6e-11 |
| 7.35M paper recipe (262k) | Unobserved Confounder | 0.029 | 0.0071 | 0.35 [0.28, 0.39] | 94% | 2.0e-17 |
| 7.35M paper recipe, 1000 bins | Prior (held out) | 0.019 | 0.001 | 1 [0.99, 1] | 57% | 3.1e-04 |
| 7.35M paper recipe, 1000 bins | Authors' prior (held out) | 0.0017 | 1.4e-04 | 0.85 [0.65, 0.89] | 78% | 3.3e-23 |
| 7.35M paper recipe, 1000 bins | Observed Confounder | 6.8e-04 | 9.1e-05 | 0.46 [0.27, 0.72] | 83% | 2.7e-08 |
| 7.35M paper recipe, 1000 bins | Observed Mediator | 0.0099 | 1.5e-04 | 0.78 [0.31, 0.84] | 80% | 3.9e-14 |
| 7.35M paper recipe, 1000 bins | Confounder + Mediator | 6.2e-04 | 1.9e-04 | 0.26 [0.14, 0.45] | 83% | 2.1e-09 |
| 7.35M paper recipe, 1000 bins | Back-Door | 6.4e-04 | 5.1e-05 | 0.56 [0.31, 0.78] | 88% | 2.9e-11 |
| 7.35M paper recipe, 1000 bins | Front-Door | 3.7e-04 | 4.7e-05 | 0.34 [0.28, 0.56] | 96% | 3.8e-17 |
| 7.35M paper recipe, 1000 bins | Common Effect | 2.6e-04 | 1.8e-05 | 1 [0.98, 1] | 53% | 0.05 |
| 7.35M paper recipe, 1000 bins | Unobserved Confounder | 0.027 | 0.0046 | 0.43 [0.37, 0.49] | 94% | 1.2e-16 |
