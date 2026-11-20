# Contributing to leakproof

Thanks for helping make ML results more trustworthy.

## Dev setup

```bash
git clone https://github.com/wshuv-o/leakproof
cd leakproof
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
```

## Ground rules

- **Every detector needs two tests:** one with a planted leak it must catch, and one clean
  split on which it must stay silent (see `tests/test_checks.py`). If you change a threshold,
  re-run `python benchmarks/false_positive_rate.py` and update the table in the README.
- **Numbers in the README must come from a script in this repo.** No hand-typed results.
- Keep the core dependencies to numpy, scipy and scikit-learn. Optional extras are fine for demos.
- Findings must carry evidence (counts, fractions, fold ids) and a concrete fix.
- Keep it fast: an audit of ~30k samples should take seconds, not minutes.

## Reporting a false positive / missed leak

Open an issue with a minimal script that reproduces it (synthetic data is ideal), the report
output, and what you expected.

## Good first issues

See [docs/good-first-issues.md](docs/good-first-issues.md).
