# Decision log

Interface and design decisions that affect more than one person. Code that depends on an open
decision is marked `TODO(team)` with the decision ID, e.g. `TODO(team): D2`.

Status values: `OPEN` (not agreed), `AGREED`, `SUPERSEDED` (link the replacement).

## Template

```markdown
### DN: <short title>
- **Status:** AGREED
- **Date:** YYYY-MM-DD
- **Decision:** <what we do>
- **Reason:** <why, alternatives considered>
- **Affected modules:** <e.g. data, model, evaluation>
- **Raised in:** msN
```

## Open decisions

### D1: Tuple format and tensor shapes from `load_data`
- **Status:** OPEN
- **Raised in:** ms1
- **Question:** Exact contents and order of each yielded sample, dtype (numpy vs torch), and shapes.
  Sheet minimum: `(X_ob, y_ob, X_in, y_in)` with treatment in column 0 of X, plus observational
  outcomes of the query points (for Dont-PFN) and ground-truth CATE. Batch shape for the model,
  e.g. `(batch, rows, features)`.
- **Proposal (implemented on `b/vendor-upstream-and-fix-data`, 2026-11-14):** each item is a
  `dopfn.data.CausalDataset` NamedTuple `(X_ob, y_ob, X_in, y_in, y_in_ob, cate)` of CPU `float32`
  torch tensors, `X` of shape `(n, F)`, all `y`/`cate` of shape `(n,)`, treatment in column 0.
  No batch dimension: batching and padding belong to D2. Covariates are the visible ancestors of `y`
  (Do-PFN-prior also uses descendants of `y`).
- **Affected modules:** data, model, training, evaluation

### D2: Padding of datasets with different numbers of rows and features in a batch
- **Status:** OPEN
- **Raised in:** ms1
- **Question:** Pad features to a fixed max with zeros (TabPFN style)? Batch only datasets of equal
  row counts, or pad rows and mask them? Who pads (loader collate fn vs model adapter)?
- **Proposal (implemented on `b/model`, 2026-11-14):** one `n_train` / `n_test` per batch (sampled
  per training step), no row padding. Feature columns are padded with NaN by
  `dopfn.model.adapter.to_model_batch`; the model masks all-NaN columns in the attention between
  features, so padding provably does not change the output (`tests/test_model.py`).
- **Affected modules:** data, model, training

### D3: How the observational/query split is passed to the model
- **Status:** OPEN
- **Raised in:** ms1
- **Question:** The sheet's `forward(X, y_ob)` implies the split index is `y_ob.shape[1]`
  (rows of `X` after that are queries). Is that enough, or do we pass an explicit index / mask
  (needed if rows are padded, see D2)?
- **Proposal (implemented):** yes, `n_ob = y_ob.shape[1]`; rows are not padded (D2), so the sheet
  signature `forward(X, y_ob)` is enough.
- **Affected modules:** model, training, evaluation

### D4: Normalization of x and y, and who does it
- **Status:** OPEN
- **Raised in:** ms1
- **Question:** Standardize per dataset using observational statistics only? Done by
  `transformation` in `load_data` or inside the model/Regressor? The bar distribution bin borders
  depend on the y scale, and predictions must be mapped back to the original scale for metrics.
- **Proposal (implemented):** no `transformation` needed for the model. Inside the model, features
  (except the binary treatment) are z-normalized per column and `y_ob` per dataset, using only the
  observational rows. The bar distribution lives on the normalized y scale; its borders are
  quantiles of normalized prior targets and are stored in the model. `Regressor` maps predictions
  back (`denormalize_y`), so its outputs are on the original scale. Targets outside the borders are
  clamped into the edge bins (a full-support bar distribution would be the next step).
- **Affected modules:** data, model, evaluation

### D5: Query covariates x^in: pre-treatment values with shared noise
- **Status:** OPEN
- **Raised in:** ms1
- **Question:** Follow the paper (x^in from the unintervened SCM, y^in from the intervened SCM with
  the same noise; mediators in x^in keep their factual values)? See `docs/paper-notes.md`.
- **Proposal (implemented):** yes, follow the paper. Do-PFN's own evaluation does the same
  (`TabularDataset.generate_valid_split` uses `x_obs` with only column 0 replaced). Tested in
  `tests/test_data.py::test_mediator_keeps_factual_value_in_queries`.
- **Affected modules:** data (and interpretation of results in evaluation)

### D6: Train, validation and test split without overlap
- **Status:** OPEN
- **Raised in:** ms1
- **Question:** Split by seed ranges, by SCM, or both? How to guarantee no SCM/dataset is shared
  between training, validation and test? Case studies are test-only?
- **Proposal (implemented):** prior dataset `i` of a stream with base seed `s` uses
  `derive_seed(s, i)` (NumPy `SeedSequence`), so streams with different base seeds never share a
  dataset. Use e.g. seed 0 for training, 1 for validation, 1000 for the test set
  (`configs/eval/default.yaml`). Case studies are test-only.
- **Affected modules:** data, training, evaluation

### D8: Ground-truth CATE
- **Status:** OPEN
- **Raised in:** ms1
- **Question:** The sheet defines CATE = E[y | do(1), x] − E[y | do(0), x]. On synthetic data we
  can compute it exactly only per unit.
- **Proposal (implemented):** `cate` of a query row is `y(do(1), ε) − y(do(0), ε)` with the row's
  own noise ε. This is exactly how the Do-PFN case studies define it (checked on all 8 case
  studies: `y_int − y_obs = (t_int − t_obs) · cate`), so prior and case studies are comparable.
  Its expectation given x is the CATE. The earlier Monte Carlo estimate (fix the visible pre-treatment
  covariates, resample all other noise) computed E[y | do(t), do(x)], which is wrong when a hidden
  variable affects both x and y.
- **Affected modules:** data, evaluation

### D9: Dataset locations on the cluster
- **Status:** OPEN
- **Raised in:** ms1
- **Proposal:** converted case studies in `/home/space/datasets/dopfn_case_studies/<Case_Study>/`
  (override with `$DOPFN_CASE_STUDY_ROOT`), fixed prior test sets in
  `/home/space/datasets/dopfn_prior_<split>/`. Both written by `scripts/generate_data.py`,
  then `chmod -R a+r`.
- **Affected modules:** data, evaluation

### D10: Location and return format of `train_apply`
- **Status:** OPEN
- **Raised in:** ms2
- **Question:** The sheet fixes `train_apply(method='do-pfn', dataset='observed_confounder', ...)`
  returning predicted interventional outcomes and CATEs for the test data of `dataset`. Which module,
  and in what form (a case study has 100 test datasets)?
- **Proposal:** a shared module `dopfn.experiment` (it uses data, model, training and baselines),
  exported as `dopfn.train_apply`. Returns one `(y_in_pred, cate_pred)` pair of `(n,)` arrays per test
  dataset, in the order `load_data` yields them, so the evaluation can pair them with the ground
  truth. Checkpoints are found by method and seed under a configurable directory; if none is found,
  the model is trained with the ms2 config.
- **Affected modules:** data, model, training, baselines, evaluation

### D11: TabPFN (v2) as base learner on the cluster
- **Status:** OPEN
- **Raised in:** ms2
- **Question:** The sheet asks for the pre-trained TabPFN (v2) as base learner of the S- and
  T-learner, as in the paper. Which `tabpfn` package version gives the v2 weights, how are the
  weights downloaded on the cluster (internet access, licence or token), and where are they stored?
- **Proposal (implemented 2026-12-10):** `tabpfn==2.0.9` (optional group `tabpfn` in
  `pyproject.toml`). Checked in the package sources: up to 2.2.x the only model version is v2 (the
  paper's); later packages default to v2.5 or newer. 2.0.9 sends no telemetry (2.2 adds a telemetry
  dependency) and downloads the public weights from HuggingFace without a token. It needs
  scikit-learn < 1.7, so it runs in its own container (`cluster/dopfn-tabpfn.def`, `hydra.sh setup
  --tabpfn`) with the weights stored in the image. Hyperparameters: package defaults (8 ensemble
  members), to be justified in the report. The authors' `DoPFNRegressor` runs in the same container.
- **Checked (2026-12-10):** runs on Hydra; the S-/T-learner evaluation of all case studies ran on an
  A100 (`outputs/eval/ms2/scores/*.json`). Still to agree: the hyperparameter justification.
- **Affected modules:** baselines, evaluation

### D12: Seeds and significance test
- **Status:** AGREED (Abdalla, 2026-12-10): as proposed, plus the "holds" rule in `ms2/plan.md`
  ("Analysis plan")
- **Raised in:** ms2
- **Question:** How many training seeds for Do-PFN and Dont-PFN, and how to test whether differences
  are significant?
- **Proposal:** 5 training seeds per model (about 15 GPU hours at the ms1 budget). Per case study,
  a paired Wilcoxon signed-rank test over datasets (same datasets for all methods), per seed and on
  the seed-averaged errors; spread over seeds reported as std. The paper uses a Friedman test with a
  post-hoc Nemenyi test (Autorank, critical difference plots), which we could add for the
  comparison of all methods.
- **Affected modules:** training, evaluation

### D13: Case studies with and without unobserved confounding (ms2 R4)
- **Status:** OPEN
- **Raised in:** ms2
- **Question:** The sheet asks to distinguish case studies with and without unobserved confounding.
  Which are which?
- **Proposal:** decide from the graphs stored in the authors' case-study data (see
  `docs/paper-notes.md`), not from the paper's text: only Unobserved Confounder has a hidden
  confounder. Back-Door and Front-Door hide a mediator (no hidden confounder), the other four hide
  nothing. The report states this and that Front-Door differs from the paper's description; the
  paper's unconfoundedness split (Figure 11) is shown as a second view where useful.
- **Affected modules:** evaluation, report

### D14: Training prior for the ms2 runs
- **Status:** AGREED (implementation); the choice of prior follows the pilot (`ms2/plan.md`)
- **Date:** 2026-12-10
- **Question:** Train Do-PFN / Dont-PFN on our ms1 prior (`dopfn.data.prior`, built on
  Do-PFN-prior) or on the authors' prior (`Do-PFN/priors/doscm.py`)?
- **Facts:** `docs/paper-notes.md`, section "The authors' prior vs. ours". Our prior has few and
  weakly confounded datasets (28%, propensity std median 0.09; authors about 57%, a third of them
  with a hidden confounder) and a different SCM family and noise level than the one the case studies
  come from.
- **Options:** (a) keep our prior and report the mismatch; (b) use the authors' released prior code
  with its two bugs fixed and the gaps closed as listed in the paper notes (one SCM per dataset,
  explicit seeds, both potential outcomes for the CATE); (c) rebuild the authors' process inside
  `dopfn.data`.
- **Decision (2026-12-10, Abdalla):** implement the authors' prior from their code and choose by a
  4000-step pilot {our prior, authors' prior} x {1.1M, 7.35M parameters} plus Dont-PFN on both,
  with the decision rules of `ms2/plan.md`. Implemented as `dopfn.data.authors_prior`: it repeats
  the steps of `doscm.get_batch` with the authors' unchanged building blocks
  (`Do-PFN/priors/playground_scm/`), because `get_batch` does not run as released; selected by
  `source: authors` in a prior config (`configs/data/prior_authors.yaml`).
- **Update (2026-12-10, after the pilot, Abdalla):** the fixed rule picked our prior (authors' prior
  not "clearly better": CATE ratio 0.84, p = 0.04), but only the authors' prior reproduced Do-PFN >
  Dont-PFN. Result runs on **both** priors (`ms2/plan.md`, "Pilot result"); scope in D15.
- **Affected modules:** data, training, report (Methodology: where and why we differ from the paper)

### D15: Scope of the ms2 result runs
- **Status:** AGREED (Abdalla, 2026-12-10), with Dont-PFN partners for every budget and size run and
  the paper-recipe pair as a second step (`ms2/plan.md`, "Current state", "Analysis plan")
- **Raised in:** ms2
- **Question:** Which models, priors, budgets and seeds make up the results of the report?
- **Proposal:** the sheet asks for small scale on the ms1 prototype, so the result runs are the ms1
  model (1.1M parameters), Do-PFN and Dont-PFN, 30000 steps, 5 seeds, on our prior and on the
  authors' prior. Budget runs (100k steps; 7.35M parameters at 30k steps; seed 0) only check whether
  more compute would change the qualitative findings (Methodology). No large-model result runs, no
  learning-rate sweeps. A run with the authors' full training recipe is a possible second step.
- **Affected modules:** training, evaluation, report

## Agreed decisions

### D7: External code is copied into the repo
- **Status:** AGREED
- **Date:** 2026-11-14
- **Decision:** External code may be copied into the repo (one top-level folder per repo) and changed or combined as needed.
  Do-PFN and Do-PFN-prior are copied (code only) at fixed commits; `dopfnprior` is installed by our
  `pyproject.toml`. For each copy, `docs/third-party.md` records source and commit, and changes
  are marked `MODIFIED (dopfn replication)`. Large binaries (checkpoints, pretrained model) and data
  stay out of git (size; data goes to the cluster as the sheet asks); notebooks stay out because the
  sheet forbids submitting them.
- **Reason:** Recommended by the supervisor; the sheet asks us to start from Do-PFN-prior and to base
  the training loop on it. The earlier rule "do not copy external repos" was our own and is not in
  the sheet; it is withdrawn. A pip/git dependency on Do-PFN-prior also pulled in TFM-Playground just
  for `get_default_device`, and the case-study pickles need the Do-PFN code to be importable.
  2026-12-10: the supervisor confirmed (to Abdalla) that we may use all code of the Do-PFN and
  Do-PFN-prior repositories, including the authors' prior (relevant for D14). The ms2 sheet still
  asks to justify every hyperparameter rather than copy it from the paper.
- **Affected modules:** all
- **Raised in:** ms1
