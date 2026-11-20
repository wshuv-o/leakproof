"""Assertion helpers for CI: fail a test (or a pipeline run) when leakage is detected."""

from __future__ import annotations

from typing import Any

from ._report import Report
from .audit import audit

__all__ = ["LeakageError", "assert_no_leakage"]


class LeakageError(AssertionError):
    """Raised by :func:`assert_no_leakage`; carries the full :class:`Report` as ``.report``."""

    def __init__(self, report: Report, fail_on: str):
        self.report = report
        self.fail_on = fail_on
        bad = report.filter(fail_on)
        super().__init__(
            f"{len(bad)} leakage finding(s) at severity >= {fail_on}\n\n" + str(report)
        )


def assert_no_leakage(X: Any, y: Any = None, *, fail_on: str = "medium", **audit_kwargs: Any) -> Report:
    """Run :func:`leakproof.audit` and raise :class:`LeakageError` on findings >= ``fail_on``.

    Returns the report when the audit passes, so it can still be logged.

    >>> from leakproof import assert_no_leakage, SubjectKFold
    >>> assert_no_leakage(X, y, groups=subject, splitter=SubjectKFold(5))  # doctest: +SKIP
    """
    rep = audit(X, y, **audit_kwargs)
    if rep.has_leakage(fail_on):
        raise LeakageError(rep, fail_on)
    return rep
