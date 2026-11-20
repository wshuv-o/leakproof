"""Findings and reports returned by :func:`leakproof.audit`."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterator, List, Optional

SEVERITIES = ("info", "low", "medium", "high", "critical")
_RANK = {s: i for i, s in enumerate(SEVERITIES)}


def severity_rank(severity: str) -> int:
    """Return the integer rank of a severity name (``info`` = 0 ... ``critical`` = 4)."""
    try:
        return _RANK[severity]
    except KeyError:
        raise ValueError(f"unknown severity {severity!r}; expected one of {SEVERITIES}") from None


@dataclass
class Finding:
    """One detected (or suspected) leakage problem.

    Attributes
    ----------
    check : str
        Name of the detector that produced the finding (e.g. ``"group_overlap"``).
    severity : str
        One of ``info``, ``low``, ``medium``, ``high``, ``critical``.
    message : str
        One-line human readable description.
    evidence : dict
        Machine-readable numbers backing the finding (counts, fractions, fold ids).
    fix : str
        Concrete suggestion for removing the leak.
    """

    check: str
    severity: str
    message: str
    evidence: Dict[str, Any] = field(default_factory=dict)
    fix: str = ""

    def __post_init__(self) -> None:
        severity_rank(self.severity)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        lines = [f"[{self.severity.upper()}] {self.check}: {self.message}"]
        if self.evidence:
            ev = ", ".join(f"{k}={_fmt(v)}" for k, v in self.evidence.items())
            lines.append(f"    evidence: {ev}")
        if self.fix:
            lines.append(f"    fix: {self.fix}")
        return "\n".join(lines)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)) and len(v) > 8:
        return "[" + ", ".join(_fmt(x) for x in v[:8]) + f", ... ({len(v)} total)]"
    return str(v)


@dataclass
class Report:
    """Collection of :class:`Finding` objects plus metadata about what was audited."""

    findings: List[Finding] = field(default_factory=list)
    checks_run: List[str] = field(default_factory=list)
    checks_skipped: Dict[str, str] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    # -- container protocol -------------------------------------------------
    def __iter__(self) -> Iterator[Finding]:
        return iter(self.findings)

    def __len__(self) -> int:
        return len(self.findings)

    def __getitem__(self, i: int) -> Finding:
        return self.findings[i]

    # -- queries ------------------------------------------------------------
    def filter(self, min_severity: str = "low", check: Optional[str] = None) -> List[Finding]:
        """Findings at or above ``min_severity`` (optionally from one check only)."""
        r = severity_rank(min_severity)
        return [
            f
            for f in self.findings
            if severity_rank(f.severity) >= r and (check is None or f.check == check)
        ]

    def has_leakage(self, min_severity: str = "medium") -> bool:
        """True if any finding is at or above ``min_severity``."""
        return bool(self.filter(min_severity))

    @property
    def max_severity(self) -> Optional[str]:
        if not self.findings:
            return None
        return max(self.findings, key=lambda f: severity_rank(f.severity)).severity

    @property
    def ok(self) -> bool:
        """True when nothing at ``medium`` or above was found."""
        return not self.has_leakage("medium")

    # -- serialisation ------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "max_severity": self.max_severity,
            "findings": [f.to_dict() for f in self.findings],
            "checks_run": list(self.checks_run),
            "checks_skipped": dict(self.checks_skipped),
            "meta": self.meta,
        }

    def to_json(self, **kwargs: Any) -> str:
        kwargs.setdefault("indent", 2)
        return json.dumps(self.to_dict(), default=_json_default, **kwargs)

    def summary(self) -> str:
        counts = {s: 0 for s in SEVERITIES}
        for f in self.findings:
            counts[f.severity] += 1
        parts = [f"{counts[s]} {s}" for s in reversed(SEVERITIES) if counts[s]]
        status = "OK" if self.ok else "LEAKAGE DETECTED"
        return f"leakproof: {status} ({', '.join(parts) if parts else 'no findings'})"

    def __str__(self) -> str:
        order = sorted(self.findings, key=lambda f: -severity_rank(f.severity))
        lines = [self.summary()]
        if self.meta:
            lines.append(
                "  audited: " + ", ".join(f"{k}={_fmt(v)}" for k, v in self.meta.items())
            )
        lines.append("  checks run: " + (", ".join(self.checks_run) or "none"))
        for name, why in self.checks_skipped.items():
            lines.append(f"  skipped {name}: {why}")
        for f in order:
            lines.append("")
            lines.append(str(f))
        return "\n".join(lines)

    def _repr_markdown_(self) -> str:  # pragma: no cover - notebook nicety
        rows = ["| severity | check | message | fix |", "|---|---|---|---|"]
        for f in sorted(self.findings, key=lambda f: -severity_rank(f.severity)):
            rows.append(f"| {f.severity} | {f.check} | {f.message} | {f.fix} |")
        return f"**{self.summary()}**\n\n" + "\n".join(rows)


def _json_default(o: Any) -> Any:
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    return str(o)
