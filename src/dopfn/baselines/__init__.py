"""Baselines (owner: Person C; ms2 additions by B, see docs/milestones/ms2/plan.md).

Every baseline exposes ``fit`` / ``predict`` / ``predict_cate``.
"""

from dopfn.baselines.metalearners import SLearner, TLearner, tabpfn_regressor
from dopfn.baselines.reference import AuthorsDoPFN
from dopfn.baselines.simple import GroupMeanDifference, ObservationalRegression

__all__ = [
    "AuthorsDoPFN",
    "GroupMeanDifference",
    "ObservationalRegression",
    "SLearner",
    "TLearner",
    "tabpfn_regressor",
]
