# Resources

## Code
- **Do-PFN** (paper code: pre-trained model, prior, case studies): https://github.com/jr2021/Do-PFN
- **Do-PFN-prior** (starting point for our prior: simple configurable SCM prior compatible with
  nanoTabPFN; only generates observational data, no designated treatment):
  https://github.com/oossen/Do-PFN-prior
- **nanoTabPFN** (Pfefferle et al., minimal TabPFN with a scikit-learn-like interface):
  https://github.com/automl/nanoTabPFN
- **TFM-Playground** (nanoTabPFN training loop): https://github.com/automl/TFM-Playground
- **TabPFN** (Hollmann et al., Nature 2025; base learner of the S- and T-learner in ms2): https://github.com/PriorLabs/TabPFN

Do-PFN and Do-PFN-prior are copied into `Do-PFN/` and `Do-PFN-prior/` (see `docs/third-party.md` for commits
and changes). Code from the other repos may be copied in the same way and adapted as needed (decision
D7). Do not assume how a repo is structured. Inspect it before relying on any API.

## Literature
- Robertson et al., "Do-PFN: In-Context Learning for Causal Effect Estimation", NeurIPS 2025,
  arXiv:2506.06039 (`docs/papers/Do-PFN.pdf`).
- Müller et al., "Transformers Can Do Bayesian Inference", ICLR 2022.
- Peters, Janzing, Schölkopf, "Elements of Causal Inference", MIT Press 2017.
- Hollmann et al., "Accurate predictions on small data with a tabular foundation model", Nature 2025 (TabPFN v2).
- Künzel et al., "Metalearners for estimating heterogeneous treatment effects using machine learning", PNAS 2019 (S-/T-learner).
- PyTorch docs: https://pytorch.org/docs/stable/index.html
- scikit-learn docs: https://scikit-learn.org/stable/documentation.html

## Submission
- Report: via ISIS, course LaTeX template, max 10 pages, no code.
- Code: GitHub repo shared with `marvinsxtr`, submitted commit tagged `msN`, runnable on the cluster.

## Infrastructure
- Hydra cluster documentation (copy): `docs/hydra-cluster.md`. Our step-by-step guide: `cluster/README.md`.
- Supervisor GitHub handle: `marvinsxtr` (needs access to the repo).
- Cluster datasets: `/home/space/datasets/<dataset>`, made readable with `chmod -R a+r`.
