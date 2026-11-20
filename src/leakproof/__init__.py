"""leakproof - catch evaluation leakage in ML experiments.

>>> import leakproof
>>> report = leakproof.audit(X, y, groups=subject, times=windows, splitter=cv)  # doctest: +SKIP
>>> print(report)                                                               # doctest: +SKIP
"""

from ._report import SEVERITIES, Finding, Report
from .audit import ALL_CHECKS, audit
from .inflation import InflationResult, estimate_inflation
from .splitters import (
    LeaveOneSessionOut,
    LeaveOneSubjectOut,
    PurgedKFold,
    SessionKFold,
    SubjectKFold,
    make_groups,
)
from .testing import LeakageError, assert_no_leakage

__version__ = "0.1.0"

__all__ = [
    "audit",
    "ALL_CHECKS",
    "Finding",
    "Report",
    "SEVERITIES",
    "estimate_inflation",
    "InflationResult",
    "assert_no_leakage",
    "LeakageError",
    "SubjectKFold",
    "LeaveOneSubjectOut",
    "SessionKFold",
    "LeaveOneSessionOut",
    "PurgedKFold",
    "make_groups",
    "__version__",
]
