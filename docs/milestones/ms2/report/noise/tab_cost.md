| Method | Training | Inference per dataset (median) | Hardware |
|---|---|---|---|
| Do-PFN | 93 min per run (5 runs) | 0.0083 s | NVIDIA A100 80GB PCIe |
| Dont-PFN | 92 min per run (5 runs) | 0.0081 s | NVIDIA A100 80GB PCIe |
| S-learner | none (pre-trained TabPFN) | 0.88 s | NVIDIA A100 80GB PCIe |
| T-learner | none (pre-trained TabPFN) | 1.2 s | NVIDIA A100 80GB PCIe |
| Group means | none | 7.0e-04 s | NVIDIA A100 80GB PCIe |
| Do-PFN (authors) | none (pre-trained by the authors) | 1.6 s | NVIDIA A100 80GB PCIe |
