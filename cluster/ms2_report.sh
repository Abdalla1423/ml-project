#!/bin/bash
# ms2 report material for both priors (figures, tables, setup sheet) -> docs/milestones/ms2/report/.
# Run on Hydra from the repo root (CPU node, ~5 min):
#   export PYTHONPATH=$PWD/src:$PWD/Do-PFN-prior APPTAINER_BINDPATH=/home/space
#   srun -p cpu-2h -c 8 --mem=32G -t 60 apptainer exec ~/containers/dopfn.sif bash cluster/ms2_report.sh
set -e
export DOPFN_CASE_STUDY_ROOT=/home/space/datasets/dopfn_case_studies
R=docs/milestones/ms2/report
python scripts/make_ms2_report.py --eval-dir outputs/eval/ms2 --train-dir outputs/train \
  --compare-eval-dir outputs/eval/ms2-authors --labels "our prior" "authors' prior" \
  --cost-eval-dir outputs/eval/timing-gpu \
  --budget "1.1M 30k (5 seeds)=outputs/eval/ms2" \
  --budget "1.1M 100k=outputs/eval/budget-ours-small-100k" \
  --budget "7.35M 30k=outputs/eval/budget-ours-large-30k" \
  --prior-overview "our prior=outputs/eval/ms2" \
  --prior-overview "+ hard assignment=outputs/eval/ms2-threshold" \
  --prior-overview "+ authors' noise=outputs/eval/ms2-noise" \
  --prior-overview "+ both=outputs/eval/ms2-threshold-noise" \
  --prior-overview "authors' prior=outputs/eval/ms2-authors" \
  --out $R/ours
python scripts/make_ms2_report.py --eval-dir outputs/eval/ms2-authors outputs/eval/ms2 --train-dir outputs/train/authors \
  --compare-eval-dir outputs/eval/ms2 --labels "authors' prior" "our prior" \
  --cost-eval-dir outputs/eval/timing-gpu \
  --budget "1.1M 30k (5 seeds)=outputs/eval/ms2-authors" \
  --budget "1.1M 100k=outputs/eval/budget-authors-small-100k" \
  --budget "7.35M 30k=outputs/eval/budget-authors-large-30k" \
  --budget "7.35M 30k, 1000 bins=outputs/eval/budget-authors-large-30k-1000bins" \
  --budget "7.35M 100k, 1000 bins=outputs/eval/budget-authors-large-100k-1000bins" \
  --budget "7.35M paper recipe (262k)=outputs/eval/paper" \
  --budget "7.35M paper recipe, 1000 bins=outputs/eval/paper-1000bins" \
  --out $R/authors
# Prior test: our prior with hard (threshold) treatment assignment; baselines from outputs/eval/ms2.
python scripts/make_ms2_report.py --eval-dir outputs/eval/ms2-threshold outputs/eval/ms2 \
  --train-dir outputs/train/threshold \
  --compare-eval-dir outputs/eval/ms2 --labels "hard assignment" "our prior" \
  --out $R/threshold
# Second prior test: hard assignment plus the authors' noise levels.
python scripts/make_ms2_report.py --eval-dir outputs/eval/ms2-threshold-noise outputs/eval/ms2 \
  --train-dir outputs/train/threshold-noise \
  --compare-eval-dir outputs/eval/ms2-threshold --labels "hard assignment + authors' noise" "hard assignment" \
  --out $R/threshold-noise
# Third prior test: our prior with only the authors' noise levels (soft assignment kept).
python scripts/make_ms2_report.py --eval-dir outputs/eval/ms2-noise outputs/eval/ms2 \
  --train-dir outputs/train/noise \
  --compare-eval-dir outputs/eval/ms2 --labels "authors' noise" "our prior" \
  --out $R/noise
echo REPORT DONE
