| Method | Training | Inference per dataset (median) | Hardware |
|---|---|---|---|
| Do-PFN | 100 min per run (5 runs) | 0.0083 s | NVIDIA A100 80GB PCIe |
| Dont-PFN | 92 min per run (5 runs) | 0.0079 s | NVIDIA A100 80GB PCIe |
| S-learner | none (pre-trained TabPFN) | 0.87 s | NVIDIA A100 80GB PCIe |
| T-learner | none (pre-trained TabPFN) | 1.2 s | NVIDIA A100 80GB PCIe |
| Group means | none | 3.9e-04 s | NVIDIA A100 80GB PCIe |
| Do-PFN (authors) | none (pre-trained by the authors) | 0.32 s | NVIDIA A100 80GB PCIe |
