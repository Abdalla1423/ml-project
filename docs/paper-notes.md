# Paper notes: Do-PFN

**Do-PFN: In-Context Learning for Causal Effect Estimation.** Robertson, Reuter, Guo, Hollmann, Hutter,
Schölkopf. NeurIPS 2025, arXiv:2506.06039. PDF: `docs/papers/Do-PFN.pdf`.

These notes summarize the paper for implementation. They are valid across all milestones.

## The idea

- **Task.** Given an *observational* tabular dataset of treatment $t \in \{0,1\}$, covariates $x$ and
  outcome $y$, predict the outcome under an *intervention* $do(t)$ for new query points, i.e. the
  conditional interventional distribution (CID) $p(y \mid do(t), x)$. From it, compute the CATE
  $\tau(x) = E[y \mid do(1), x] - E[y \mid do(0), x]$.
- **Why it's hard.** A regression fitted on observational data learns $p(y \mid t, x)$, which differs
  from $p(y \mid do(t), x)$ whenever there are confounders, mediators or hidden variables.
- **Method.** Do-PFN is a TabPFN-style transformer (prior-data fitted network). It is pre-trained on
  millions of synthetic datasets drawn from random structural causal models (SCMs). In each training
  step, the context is observational data from an SCM, and the targets are *interventional* outcomes
  from the same SCM. The model thereby meta-learns to do causal adjustment in context, without being
  given the causal graph.

## Algorithm 1 (one pre-training step)

1. Sample a random SCM $\psi$ from the prior.
2. Sample $M_{ob} \sim \text{Uniform}\{M_{min}, \dots, M_{max}\}$ observational rows $(t, x, y)$ by
   running the SCM normally.
3. Set $M_{in} = M_{max} - M_{ob}$. For each query row $k$:
   - sample a fresh noise vector $\epsilon_k$,
   - compute the covariates $x^{in}_k$ from the **unintervened** SCM with that noise
     ("pre-treatment" values),
   - sample $t^{in}_k$ from a prior over treatment values (binary),
   - apply $do(t^{in}_k)$ (cut incoming edges into the treatment, fix its value) and compute
     $y^{in}_k$ in the intervened SCM **with the same noise** $\epsilon_k$ (descendants of $t$,
     e.g. mediators, are recomputed).
4. Loss is $\sum_k -\log q_\theta(y^{in}_k \mid do(t^{in}_k), x^{in}_k, D_{ob})$, then one gradient
   step (Adam, mini-batches of datasets).

**Subtlety in step 3.** If a covariate is a mediator (downstream of $t$), the model is conditioned on
its factual pre-intervention value, while $y^{in}$ uses the recomputed mediator. The team still needs
to confirm this choice (see `docs/decisions.md`, D5).

## Prior details (paper Appendix C, D.1)

- Random DAG via topological ordering. Number of nodes varies (v1 up to 10, v1.1 up to 60).
- Additive noise mechanisms $z_k = \gamma(\sum_{l \in PA(k)} w_l z_l) + \epsilon_k$.
- Nonlinearity $\gamma$ sampled uniformly from $\{x^2, \text{ReLU}, \tanh\}$ per node.
- Weights Kaiming-uniform, $w_l \sim U(-1/\sqrt{|PA(k)|}, 1/\sqrt{|PA(k)|})$.
- Root noise std $\sigma_{exo} \sim U[1,3]$. Additive noise std $\sigma_\epsilon = 0.3 \beta$,
  $\beta \sim \text{Beta}(1,5)$. Gaussian noise.
- Dataset size $M_{min} = 10$, $M_{max} = 2200$.
- **Caution:** Table 1 in the paper has errors in the case-study equations. Trust Figure 2 and the
  authors' code over Table 1.

## Model

- TabPFN architecture, 7.3M parameters. The only change is an indicator telling the model that
  column 0 is the treatment.
- Output head is a **bar distribution** (histogram over bins of $y$), trained with NLL.
  Do-PFN v1 trained 48h on one RTX 2080, v1.1 96h.
- CATE is the mean of the predicted distribution under $do(1)$ minus the mean under $do(0)$.

### The authors' checkpoint (read from `Do-PFN/artifacts/model_submitit_*.cpkt`, `config`)

The released Do-PFN weights state their training setup; use these, not guesses, when we justify
our hyperparameters.

| Setting | Authors | Ours (ms1/ms2 main runs) |
|---|---|---|
| Parameters | 7.34M | 1.09M |
| d_model / layers / heads / d_ff | 192 / 12 / 6 / 768 | 128 / 4 / 4 / 256 |
| Output bins | 100 | 1000 |
| Steps | 2048 epochs x 128 = 262144 (continued from an earlier checkpoint) | 30000 |
| Batch size (datasets per step) | 4 | 16 |
| Rows per dataset | 2200 | 250-1200 (50-1000 observational + 200 query) |
| Peak learning rate / warmup | 8.5e-5 / 256 epochs = 32768 steps | 3e-4 / 1000 steps |
| Dropout / mixed precision | 0 / yes | 0 / no |

Datasets seen: authors about 1.05M, ours 0.48M (and smaller ones).

**Learning-rate schedule (verified 2026-12-10).** The checkpoint's optimizer (Adam, betas 0.9/0.999,
weight decay 0) ends at lr = 3.979331822558305e-15. Linear warmup over 256 epochs (32768 steps), then
cosine decay to 0 at step 262144 with peak 8.485e-5 gives exactly this value at the last step, so the
authors used the same schedule type as we do (warmup + cosine to 0) and trained all 2048 epochs
(`trained_epochs_until_now` = 2048 at the top level of the checkpoint; the 1907 inside `config` is
from an earlier save). Differences: peak lr (8.5e-5 at batch 4; linearly scaled to batch 16: 3.4e-4,
ours 3e-4), warmup share (12.5% vs. our fixed 1000 steps: 3% of 30k, 1% of 100k), datasets per run. Our model reproduces their
size exactly with d_model 192, 12 layers, 6 heads, d_ff 768, 100 bins (7.35M).

**What a one-to-one rerun of their training could and could not copy (checked 2026-12-10).**
- Their repo has **no training loop** (`Do-PFN/` holds model, prior, inference only; `utils.py`
  has just `set_lr`). A rerun means their settings in our loop.
- Can be copied as settings: size, 100 bins, batch 4, 2200 rows, peak lr, warmup, 262144 steps,
  mixed precision, Adam without weight decay.
- **Tokens differ.** Their model (TabPFN v2 code) groups features into tokens of
  `features_per_group` = 85 columns (`Do-PFN/model/transformer.py:780-807`); with at most 6
  covariates (`max_num_features` 6) plus the treatment, all features of a row are one token. Ours
  has one token per cell (nanoTabPFN), so the same parameter count means different compute per step.
- Training-pipeline options in their config that our loop does not have: `random_feature_rotation`,
  `quantization_enabled` (with sampled quantization hyperparameters), `nan_handling_y_encoder`,
  `normalize_labels: False`, `bptt_extra_samples` 128 with `min_eval_pos` 8 (how the 2200 rows
  split into context and query rows in their loop is not documented; paper Algorithm 1:
  $n_{test} = M_{max} - n_{train}$). Their pipeline is not released, so these stay a difference.

## Evaluation in the paper

- Six synthetic case studies: Observed Confounder, Observed Mediator, Confounder + Mediator,
  Unobserved Confounder (unidentifiable), Back-Door Criterion, Front-Door Criterion. Plus Common
  Effect (randomized treatment), where plain regression matches Do-PFN.
- Metric is MSE normalized by the range of $y$:
  $\frac{1}{n}\sum_i \left(\frac{y_i - \hat y_i}{\max(y) - \min(y)}\right)^2$.
- **Dont-PFN** is the key control: same model and prior, trained on *observational* outcomes of the
  query points.
- CATE baselines: S/T/X-learners, DML, causal forest, TARNet, DragonNet, DoWhy with the true graph.
  Also RealCause and two known-graph datasets (Law School, Amazon Sales).
- Stated limitations: depends on the synthetic prior matching reality, binary treatment only, no
  truly real ground truth.

## Details needed for ms2 (Do-PFN vs. Dont-PFN, CATE)

- **Section 4.2 / Figure 3, first row (outcomes).** Do-PFN is significantly better than Random
  Forest, TabPFN (v2) and Dont-PFN. The paper's explanation: context rows come from the original SCM,
  query rows from the intervened SCM (edges into t removed), so $p(t^{ob}, y^{ob})$ and
  $p(t^{in}, y^{in})$ differ when t and the covariates are dependent. When they are independent
  (Common Effect) the mismatch disappears and regression models are as good as Do-PFN. TabPFN (v2)
  and Do-PFN are also similar when the treatment effect is small (Appendix Figure 9).
- **Section 4.3 / Figure 3, second and third rows (CATE, ATE).** CATE per Eq. (6)/(20): mean of the
  predicted distribution under $do(1)$ minus under $do(0)$. Do-PFN beats meta-learners, causal-forest
  DML, DragonNet and TARNet. The baselines get worse when unconfoundedness is violated (Appendix
  Figure 11); Do-PFN stays more consistent. Do-PFN's small CID bias is almost the same for $do(0)$
  and $do(1)$ and cancels in the CATE (Figure 14).
- **Plots and tests.** Box plots of normalized MSE over 100 datasets per case study; bars show the
  median with a 95% confidence interval. Significance: Friedman test with post-hoc Nemenyi
  (Autorank package), shown as critical difference plots (Appendix E.6).
- **Metric (Appendix D.2, Eq. 19).** $\frac{1}{n}\sum_i \left(\frac{y_i - \hat y_i}{\max(y) - \min(y)}\right)^2$.
  The ms2 sheet fixes the normaliser for **both** outcomes and CATE: the range of the true
  interventional outcomes of the dataset.
- **Baselines (Appendix D.3).**
  - Dont-PFN: same model and prior, trained to approximate the observational posterior predictive
    $p(y^{ob} \mid x^{ob}, D_{ob})$; also used for CATE.
  - TabPFN (v2): `TabPFNRegressor` on the observational data, i.e. $p(y^{ob} \mid x^{ob}, D_{ob})$.
    This equals the S-learner's outcome prediction.
  - S-learner (TabPFN): one TabPFN on treatment and covariates, CATE = prediction at t=1 minus t=0.
  - T-learner (TabPFN): separate TabPFNs for treated and control, CATE = difference of their
    predictions.
  - Also in the paper (not required for ms2): X-learner, DML (TabPFN), DoWhy (Int./Cntf.) with the
    true graph, Random Forest, Do-PFN variants.
- **Common Effect (Appendix E.4, Figure 16).** Represents a randomized controlled trial: t is sampled
  independently of $x_1$, and $y = f(x_1, t, \epsilon_y)$. Only here do standard regression models
  predict the CID about as well as Do-PFN.
- **Case-study graphs in the authors' data (checked 2026-12-10, `do_scm.graph` and `x_idcs` of the
  pickles; same as `docs/milestones/ms1/report/case_study_graphs.png`).** Observed Confounder,
  Observed Mediator, Confounder + Mediator: no hidden variable. Unobserved Confounder: two
  confounders, one observed, one hidden. **Back-Door and Front-Door have the same structure:**
  confounder observed, mediator hidden (the paper describes Front-Door with a hidden confounder and an
  observed mediator). Common Effect: t independent of the covariate. So only Unobserved Confounder
  has unobserved confounding (ms2 R4 grouping, decision D13). The paper's own unconfoundedness split
  (Appendix Figure 11) is different: it counts the mediator cases and Front-Door as violating it.
- **Uncertainty (Figure 17).** Do-PFN's predicted distribution is very uncertain on Unobserved
  Confounder (not identifiable) and on Observed Mediator.

## The authors' prior vs. ours (analysis 2026-12-10)

Why this matters: in the ms2 early check our Do-PFN was hardly better than Dont-PFN on the
confounder case studies, while the authors' model was far better. Sources: paper Appendix C, D.1,
E.2, E.3; the authors' prior code (`Do-PFN/priors/doscm.py`, `Do-PFN/priors/playground_scm/`);
the config stored in their checkpoint (`Do-PFN/artifacts/model_submitit_*.cpkt`, key `config`);
our code (`src/dopfn/data/`, `Do-PFN-prior/dopfnprior/`). Shares below come from 1000 (ours) and
300 (authors') sampled datasets.

### How far the sources go

- **The paper** fixes the SCM family (Appendix C, D.1): additive noise mechanisms
  $\gamma(\sum w_l z_l) + \epsilon$, $\gamma \in \{x^2, \mathrm{ReLU}, \tanh\}$, Kaiming-uniform
  weights, root std $U[1,3]$, noise std $0.3 \cdot \mathrm{Beta}(1,5)$, Gaussian noise only
  ("pre-trained using only Gaussian additive noise", E.3), $M_{max} = 2200$. The case studies are
  sampled from the same family. It does **not** say how treatment, outcome and covariates are chosen.
- **The released prior code** says how, but it is not exactly the code that trained the checkpoint:
  it does not run as released (`doscm.py:58-62` leaves `exo_distribution` undefined when the graph is
  sampled; `scm.binary_strategy`, read in `scm.py:112-117`, is never set; the example lacks
  `noise_dist`, `nonlins`, `exo_dist`). Compiled files left in the upstream git tree
  (`priors/__pycache__/doscm_oppo.cpython-310.pyc`, `MakeStructuralEquationsConstantNoise`) show an
  earlier version from the authors' unpublished training codebase. Upstream has only one commit
  (`90d67433`). The author's later standalone repo `github.com/jr2021/DoSCM` is a third variant.
- **The checkpoint config** gives the prior hyperparameters: `prior_type: doscm`,
  `inference_cov: pre_interventional`, 1-6 covariates, `num_unobserved` 0-4, `exo_std` $U[1,3]$,
  `noise_std` Beta with k=1, b=5, scale 0.3, `zero_one_treatment: True`, 2200 rows.

So "the paper's prior" can be rebuilt from paper + released code + checkpoint config; the gaps are
listed at the end.

### The authors' generative process (released code)

1. **Graph.** `num_features` (1-6) covariates + `num_unobserved` (0-4) hidden nodes + t + y = 3-12
   nodes. Edge probability $p \sim U(1/(\text{num\_features}+1), 1)$ (`doscm.py:43-45`), random
   topological order, every forward pair gets an edge with probability $p$ (`generators.py:129-148`).
   Dense: about 7.5 nodes and 16 edges on average.
2. **Treatment:** a random node with at least one child (`doscm.py:76-81`). Its continuous value is
   cut at a threshold into two levels (`scm.py:99-135`) before its children are computed, then coded
   0/1. For the query rows, $do(t)$ is a fair coin per row (`doscm.py:103-113`).
3. **Outcome:** a random descendant of t (`doscm.py:90-92`); a direct child of t in about 84%.
4. **Covariates:** `num_features` random nodes other than t and y (`doscm.py:120-122`); the other
   `num_unobserved` nodes are hidden. Covariates can be confounders, mediators or descendants of y.
5. **Mechanisms:** one linear layer per node, no bias, PyTorch default init
   $U(\pm 1/\sqrt{|PA|})$, activation from $\{x^2, \mathrm{ReLU}, \tanh, \mathrm{id}\}$
   (`MakeStructuralEquations.py:92-94, 185`). Roots $N(0, \sigma_{exo}^2)$ without extra noise.
6. **Query rows:** same root values and noise as the observational rows, i.e. counterfactual twins
   (`doscm.py:115`). The released code recomputes mediators after the intervention; the paper says
   the query covariates are pre-treatment values (Algorithm 1 line 14, Appendix C footnote 5).
7. **No filtering** of datasets; the treated share is not controlled.

### Differences, by expected effect on Do-PFN vs. Dont-PFN

| | Authors | Ours (ms1/ms2 main runs) |
|---|---|---|
| Treatment | random graph node, threshold binarization | new node, children among the ancestors of y; Bernoulli on sigmoid of an asinh-compressed logit (`intervention.py:79-83`) |
| Datasets with a confounder of t and y | about 57% | 28% |
| ... with a hidden confounder | about 33% | 0.6% |
| Strength of confounding | strong (threshold of a continuous cause) | weak: propensity std within a dataset median 0.09, 0.8% of rows outside [0.1, 0.9] |
| Covariate is a mediator / a descendant of y | 62% / 28% | 81% / 0% (only ancestors of y; decision D1) |
| Extra dimensions of the y node as covariates | no | 59% of datasets (post-treatment siblings of the target) |
| Mechanisms | linear (Kaiming, no bias) + 4 activations | Do-PFN-prior: weights and biases $U(-1,1)$, 28 activations incl. random sine sums, wrapped in asinh |
| Noise std (non-root / root) | $0.3 \cdot \mathrm{Beta}(1,5)$, mean 0.05 / $U[1,3]$ | $0.1 + \mathrm{Exp}(10)$, mean 0.2 / $0.2 + \mathrm{Exp}(1)$, mean 1.2 |
| Graph | 3-12 nodes, about 16 edges | 4-11 nodes, median 9 edges |
| Rows per dataset in training | 2200 | 250-1200 |
| Training | 7.3M parameters, 262k steps x 4 datasets | 1.1M parameters, 30k steps x 16 datasets |

**Reading.** With our prior, observational and interventional data rarely differ much (few
confounded datasets, weak assignment), so learning $p(y \mid do(t), x)$ instead of
$p(y \mid t, x)$ gains little: Do-PFN ≈ Dont-PFN. The paper's prior makes the two differ in most
datasets. On top, the case studies come from the authors' SCM family, which ours does not cover
well (other mechanisms, about 4x the noise std; the paper finds even 2x the noise variance "hurts
drastically", Figure 4). The paper also names the number of pre-training datasets as a key factor
(Appendix E.3, Do-PFN-Short).

**The `confounder_prob` pilot** (raises confounded datasets to 65%) only addresses one row of the
table; the weak assignment and the mechanism and noise mismatch remain.

### Gaps in the authors' code and how we close them (`dopfn.data.authors_prior`)

| Gap | Proposed choice | Reason |
|---|---|---|
| Threshold rule (`binary_strategy`) | `extreme` (random threshold, random levels below / above) | default and hard-coded in the author's later `DoSCM` repo; `mean` appears only in the released `scm.py` |
| Noise family | Gaussian | paper Appendix E.3 |
| Beta parameter order for `noise_std` | $0.3 \cdot \mathrm{Beta}(1,5)$ | paper Appendix D.1 |
| Query covariates | values before the intervention (factual) | paper Algorithm 1 line 14, footnote 5; our decision D5 |
| `random.seed(0)` in `scm.py:165` (edge draws repeat between calls) | seed every dataset explicitly | a bug, not a modelling choice |
| Batch of datasets shares one SCM in `get_batch` | one SCM per dataset | checkpoint config `batch_size_per_gp_sample: 1` |
| CATE ground truth | run the interventional pass for both levels | needed for our CATE metrics |
