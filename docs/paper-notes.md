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

Datasets seen: authors about 1.05M, ours 0.48M (and smaller ones). Our model reproduces their
size exactly with d_model 192, 12 layers, 6 heads, d_ff 768, 100 bins (7.35M).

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
