# Contributing to INVSTID

Thank you for your interest in improving INVSTID. Bug reports, documentation
fixes, tests, examples and new capabilities are all welcome.

By participating you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to contribute

- **Report a bug.** Open an issue using the bug template. Include a minimal
  example, ideally on synthetic data (`invstid.generate_ohlcv(..., seed=...)`),
  and your Python, NumPy and pandas versions.
- **Report a calculation discrepancy.** If your results differ from another
  implementation, include the parity table from `compare_to_reference`. Do
  not attach licensed market data or platform exports.
- **Propose a feature.** INVSTID is in maintenance mode (see the
  [roadmap](docs/roadmap.md)): bug fixes, compatibility updates and
  documentation come first, and new features are unlikely to be added. Open
  a feature request before writing any larger change, so we can agree on
  scope.
- **Improve documentation.** Corrections and clarifications are always valuable.

Security issues: do **not** open a public issue; see [SECURITY.md](SECURITY.md).

## Development setup

```bash
git clone https://github.com/ricarcon/invstid.git
cd invstid
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Checks to run before opening a pull request

```bash
ruff format .
ruff check .
pytest                    # full suite, including examples
python scripts/generate_figures.py   # only if you changed plotting or indicator output
```

Validation is local. GitHub Actions is disabled for this repository (the
workflow definition in `.github/workflows/` is kept for possible future
use), so no checks run automatically on pull requests. Before merging, a
maintainer runs, locally:

- `ruff format --check .` and `ruff check .`;
- the full test suite, with warnings treated as errors;
- the test suite against the minimum supported NumPy and pandas;
- the tests of the optional scikit-learn backend (`ml` extra);
- a wheel and sdist build, installed into a clean environment and
  smoke-tested;
- for releases, a publication audit of every commit (identity, messages,
  paths, added lines and fixtures) and an anonymous install from the
  release tag.

The results, including the platforms and versions tested, are recorded in
the pull request.

## Standards

**Indicator values are a contract.** The reference fixtures in
`tests/fixtures/reference/` pin every published indicator's output. A pull
request that changes those values must say so explicitly, explain why, and
be treated as a breaking change in the [CHANGELOG](CHANGELOG.md).

A new indicator or calculation needs:

1. a frozen `*Config` dataclass that validates its parameters;
2. an `add_<name>_features(df, config=None)` function that returns a copy
   with columns prefixed by the indicator name;
3. a documentation page in `docs/indicators/` with the formulas, parameters,
   output columns, warm-up behaviour, interpretation and limitations;
4. tests, including an **independent** calculation (plain Python or a
   hand-worked example), warm-up and missing-value cases, and input validation.

General expectations:

- Keep the core dependency-free beyond NumPy and pandas. Discuss new
  dependencies in an issue first.
- Use synthetic data in tests, examples and documentation. Never commit
  market data, vendor exports or credentials.
- Prefer clear code to clever code; document *why* when a choice is not obvious.
- Keep pull requests focused. Separate refactors from behaviour changes.
- Do not present an indicator or example as a trading signal or as evidence
  of profitability.

## Pull request process

1. Fork the repository and create a branch from `main`.
2. Make your change with tests and documentation.
3. Add an entry under **Unreleased** in the CHANGELOG.
4. Open a pull request and complete the template.
5. A maintainer will review and run the local validation above; the
   results are recorded in the pull request before it is merged.

## Licensing of contributions

INVSTID is licensed under the [Apache License 2.0](LICENSE). Unless you state
otherwise, any contribution you intentionally submit for inclusion is
licensed under the same terms (Apache-2.0, section 5), without additional
conditions. Only submit work you have the right to license this way.
