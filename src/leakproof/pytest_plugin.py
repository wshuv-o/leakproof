"""pytest plugin (auto-registered via the ``pytest11`` entry point).

Provides the ``leakage_guard`` fixture::

    def test_my_eval_is_clean(leakage_guard):
        leakage_guard(X, y, groups=subject, splitter=my_cv)   # fails the test on leakage

and the ``--leakproof-fail-on`` command line option (default ``medium``).
"""

from __future__ import annotations

import pytest

from .testing import assert_no_leakage


def pytest_addoption(parser):  # pragma: no cover - exercised through pytester-free smoke test
    group = parser.getgroup("leakproof")
    group.addoption(
        "--leakproof-fail-on",
        default="medium",
        choices=["info", "low", "medium", "high", "critical"],
        help="minimum finding severity that makes leakage_guard fail a test (default: medium)",
    )


@pytest.fixture
def leakage_guard(request):
    """Callable fixture: ``leakage_guard(X, y, **audit_kwargs)`` asserts no leakage."""
    default = request.config.getoption("--leakproof-fail-on", default="medium")

    def _guard(X, y=None, fail_on=None, **kwargs):
        return assert_no_leakage(X, y, fail_on=fail_on or default, **kwargs)

    return _guard
