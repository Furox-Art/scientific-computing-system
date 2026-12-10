# Contributing to Scientific Computing System

Thank you for your interest! CDS is an open-source computational science platform. Your input, whether as a researcher, engineer, or domain expert, is valuable.

## How to Contribute

1. **Open an Issue** for:
   - Bugs
   - Feature requests
   - New module ideas
   - Research use cases

2. **Pull Requests**:
   - Fork the repo
   - Create a feature branch (`git checkout -b feature/amazing-idea`)
   - Make focused changes with clear commit messages
   - Add or update tests where applicable
   - Run `ruff check .`, `ruff format --check .`, `mypy`, `pytest` (plus `mkdocs build --strict` for docs changes) before submitting; the full CI gate list is under [Run the test suite](#run-the-test-suite)
   - Open a PR with a good description

3. **Discussions**:
   - Use GitHub Discussions for broader ideas

## Development Setup

```bash
git clone https://github.com/Furox-Art/scientific-computing-system.git
cd scientific-computing-system
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
# The full suite treats every skipped test as a failure (tests/conftest.py),
# so the optional backends it exercises must all be installed: pandas, plot
# (matplotlib), property (hypothesis) and io (h5py + netCDF4), plus the test,
# dev and docs tooling. hatchling is the build backend: the editable install
# and the release-toolchain tests need it, and no extra carries it.
# This is the same set CI installs (.github/workflows/tests.yml).
pip install -e ".[test,dev,docs,pandas,plot,property,io]" "hatchling==1.33.0"

# Install pre-commit hooks (run on every commit)
pre-commit install

# Run tests (see the CI badge for the current count)
pytest

# Run linter (CI scope is the whole repo), types, and the strict docs build
ruff check .
ruff format --check .
mypy
mkdocs build --strict

# Try the CLI
cds --help
cds constants
```

A lean `pip install -e ".[test]"` is **not** enough to pass the suite: missing
optional backends turn into skipped tests, and the zero-skip quality gate in
`tests/conftest.py` counts every skip as a failure. If you only want to run a
subset of tests while developing, select them explicitly
(`pytest tests/test_core.py`) instead of shrinking the environment.

## Architecture Overview

CDS is organized as a flat package of domain modules under `src/cds/`, each one
self-contained and importable as `cds.<module>`. There is no deep inheritance
hierarchy: a module exposes plain functions and small dataclasses. This keeps
the surface readable and the import cost low.

### Layers

```
src/cds/
├── __init__.py          # Top-level re-exports (cds.core, cds.stats, …)
├── _paths.py            # Source-tree path resolution helpers
├── _version.py          # Single version string (lockstep-checked)
├── py.typed             # PEP 561 typing marker
├── __main__.py          # `python -m cds` entry point
├── cli/                # argparse CLI (cds <command>) — pure stdlib, no deps
├── core/                # Shared primitives: numeric helpers, models
├── math_utils/          # Numerical calculus, linear algebra, eigenvalues
├── scientific/          # constants.py, formulas.py (physics)
├── quantum/             # Single- & multi-qubit simulation, entanglement
├── signals/             # DFT/FFT, 2-D FFT, convolution, Butterworth IIR filters
├── optimization/        # gradient_descent, newton, adam, line_search
├── stats/               # Descriptive stats, regression, hypothesis tests, time-series
├── probability/         # Distributions and sampling
├── montecarlo/          # Monte Carlo estimation
├── diffeq/              # ODE solvers
├── numerical_integration/  # Quadrature rules (1-D + 2-D tensor-product)
├── graph/               # Graph algorithms
├── ml/                  # Dependency-free MLP (Layer, Adam-based training)
├── modeling/            # Symbolic algebra — expression trees, differentiation, MathModel
├── nlp/                 # Tokenizers, attention, mini GPT
├── data_analysis/       # DataSet / DataTable containers + optional pandas interop
├── hypothesis/          # Research hypothesis generation engine
├── bayes/               # Bayesian conjugate analysis
├── data_io/             # Memory-bounded streaming plus HDF5/NetCDF adapters
├── fractals/            # Escape-time and IFS fractals
├── genetics/            # DNA sequence analysis helpers
├── infotheory/          # Entropy, divergence and dependence measures
├── interpolate/         # Interpolation on 1-D samples and regular rectangular grids
├── pde/                 # Finite-difference PDE solvers on uniform 1-D grids
├── plot/                # Optional matplotlib scientific plots
├── provenance/          # Run manifests, hashes, tool versions, decisions
├── tools/               # Lazy scientific backends plus SciPy/SymPy/Z3 adapters
├── uncertainty/         # Monte Carlo uncertainty propagation
├── units/               # SI units, conversions, and dimensional analysis
├── validation/          # Scientific checks, cross-method verification, final audit
├── wavelets/            # Haar wavelet transforms (DWT/IDWT)
├── workflow/            # Approval-gated scientific workflow orchestration
├── knowledge/           # Knowledge-representation helpers
├── causal.py            # Assumption-gated causal effect estimators
└── sensitivity.py       # Dependency-free local parameter sensitivity analysis
```

`core/` holds shared building blocks reused across modules; everything else is a
peer. Cross-module dependencies point *toward* `core/`: a domain module may
import from `core/` but `core/` does not import domain modules.

### Dependency contract

- **Zero runtime dependencies:** the whole `cds` package, including the CLI,
  runs on the Python standard library alone (`pyproject.toml` declares
  `dependencies = []`). The CLI is built on `argparse` with small ANSI helpers
  replacing the former `typer`/`rich` implementation, and `pydantic` was dropped
  from the runtime in favour of stdlib `dataclasses`. The numerical modules are
  **pure Python**. No NumPy, no SciPy. This is a hard constraint: do not add a
  heavy dependency to a module in `src/cds/` to make a function "faster". If a
  feature genuinely needs one, gate it behind an optional extra (see
  `pyproject.toml` `[project.optional-dependencies]`, e.g. `cds[pandas]`).
  `tests/test_runtime_dependency_graph.py` enforces this claim in CI.
- **Typed:** `src/cds/py.typed` marks the package as PEP 561 typed. Keep public
  signatures annotated; `mypy` runs in CI (deliberately not a pre-commit hook; see `.pre-commit-config.yaml`).

### Result types

Several modules return small dataclasses instead of bare tuples, so callers bind
to named fields (`res.value`, `res.iterations`, `res.converged`) rather than
positions. Examples: `optimization.OptResult`, `stats.TestResult` /
`RegressionResult`. When adding a function that returns several related values,
prefer a frozen dataclass over a tuple.

### Tests

Tests live in `tests/` — roughly one `test_<module>.py` per module (some areas
split into themed files such as `test_bayes_v2.py`), plus `conftest.py`
for shared fixtures. Run the full suite with `pytest`. Property-based tests use
[Hypothesis](https://hypothesis.readthedocs.io/) (see `tests/` for examples),
prefer a property test over a hand-picked example when an invariant holds across
the input domain.

### CLI

`src/cds/cli/` registers `argparse` commands. New commands take primitive
arguments (parsed by `argparse`) and delegate to the relevant module, keep the
CLI thin and push logic into the domain module so it stays callable from Python
directly. The CLI is pure stdlib — there is no `typer`/`rich` dependency
(`src/cds/cli/_parser.py` owns the parser wiring, `src/cds/cli/_handlers.py`
owns one handler per subcommand).

## Pre-commit Hooks

The repo uses pre-commit to run Ruff (lint + format) and the standard
file-hygiene hooks on every commit. **Mypy is deliberately not a hook** — see
`.pre-commit-config.yaml`: the hook's isolated venv has no optional-extra stubs,
so `cds/data_analysis/pandas_io.py` would fail there. Mypy is gated in CI
(`mypy src/` and `mypy tests/`) and you can run `mypy src/` locally in a dev
environment that has the extras. CI runs the same Ruff checks, so locally
catching them first saves a CI round-trip.

```bash
# Install hooks (one-time, after clone)
pre-commit install

# Run on all files manually
pre-commit run --all-files

# Skip hooks for a single commit (use sparingly)
git commit --no-verify -m "wip: ..."
```

## Signed Commits (recommended)

Signed commits give cryptographic proof that you authored the change. The maintainer's commits are signed; we encourage contributors to do the same but do not require it.

### Option A: SSH signing (simplest)

```bash
# 1. Generate an SSH key (or reuse an existing one)
ssh-keygen -t ed25519 -C "your_email@example.com"

# 2. Add the PUBLIC key to GitHub: Settings → SSH and GPG keys → New SSH key
#    Paste the contents of ~/.ssh/id_ed25519.pub

# 3. Tell Git to use this key for signing
git config --global gpg.format ssh
git config --global user.signingkey ~/.ssh/id_ed25519.pub
# Or for SSH auth keys: ~/.ssh/id_ed25519

# 4. Sign your commits
git commit -S -m "fix: ..."
```

### Option B: GPG signing

```bash
# 1. Generate a GPG key
gpg --full-generate-key
# Choose RSA 4096, set Name/Email matching your git config.

# 2. Get the key ID
gpg --list-secret-keys --keyid-format=long

# 3. Export the public key
gpg --armor --export <KEY_ID> > gpg-pubkey.asc
# Add this to GitHub: Settings → SSH and GPG keys → New GPG key

# 4. Tell Git to use this key
git config --global user.signingkey <KEY_ID>

# 5. Sign your commits
git commit -S -m "fix: ..."
```

### Verifying signatures

After pushing, your commits will show a "Verified" badge on GitHub. To verify locally:

```bash
git log --show-signature -1
# gpg: Good signature from ...
```

CI does not enforce signed commits; this is a courtesy recommendation.

## Dependency Lockfile

`requirements.lock` (production), `requirements-dev.lock` (dev/test/docs) and
`requirements-build.lock` (hash-locked release build toolchain, installed in
CI and shipped in the sdist) are committed to the repo. To regenerate after editing `pyproject.toml`:

```bash
pip install pip-tools
pip-compile pyproject.toml --output-file requirements.lock
pip-compile pyproject.toml --extra dev --extra test --extra docs --output-file requirements-dev.lock
```

`requirements-build.lock` is regenerated deliberately (see its header: it is
the hash-locked Python 3.12 build/twine environment, installed with
`--require-hashes` in CI and shipped in the sdist).

## Package Name

The project is published as `scientific-computing-system` on both **PyPI** (`pip install scientific-computing-system`) and **GitHub**. The Python **import name** is the short `cds` (e.g. `import cds`); the long `scientific-computing-system` is only the install/distribution name.

> **History note:** earlier releases were published under the PyPI name `cognitive-discovery-platform`. That name is preserved on PyPI for historical installs but is no longer updated. Always install the active `scientific-computing-system` package.

## Code Style

- Ruff for linting (configured in `pyproject.toml`)
- Line length: 100 characters
- Prefer clarity and explicitness over cleverness
- All modules are **pure Python**: avoid adding heavy dependencies (NumPy, SciPy)
- Include docstrings with Args/Returns/Raises sections
- Add tests for new functionality

## Module Ideas

Looking for contributions in:
- Machine learning basics (k-means, kNN, decision trees)
- Symbolic math
- Partial differential equations (PDE) solvers
- Information theory (entropy, mutual information)
- Numerical interpolation (Lagrange, splines)
- Combinatorics and number theory

## Running Examples

```bash
python examples/quantum_demo.py
python examples/optimization_demo.py
python examples/signals_demo.py
python examples/stats_demo.py
python examples/hypothesis_demo.py
python examples/hypothesis_custom_generator.py
# See docs/research-workflows.md for embedding patterns and custom generators
```

## Contributing a New or Improved Module

- Keep it **pure Python** (no NumPy, SciPy, etc.)
- Add clear docstrings (Args, Returns, Raises)
- Write tests in `tests/test_*.py`
- Add a runnable example in `examples/`
- Update `docs/api.md` and README module table if needed
- Add entry to CHANGELOG under Unreleased
- Run `ruff check .`, `ruff format --check .`, `mypy`, and `pytest` before PR (CI also runs audit/version-discipline/property/fuzz/CodeQL/dependency-review/Scorecard/determinism/benchmarks/packaging/npm-contract/minimal-deps/ml-reference gates and the strict docs build)

## CLI and Hypothesis Contributions

- CLI is pure stdlib `argparse` (no Typer, no Rich). New commands go in
  `src/cds/cli/` — parser wiring in `_parser.py`, the handler in `_handlers.py`
- Keep help text concise and useful (`cds --help`)
- For the hypothesis module (core to "cognitive discovery"):
  - Improve `PromptTemplate` or offline generator
  - Add domain-specific ideas while keeping the Protocol clean
  - Researchers typically provide their own generator for production use cases
- Add or update smoke tests in `tests/test_cli.py` for new commands

## Documentation & Release Hygiene

- Update relevant docs/ and README when changing behavior
- Keep test count references consistent (exact count via CI and pytest --collect-only)
- Always update CHANGELOG for user-facing changes
- Follow the PR template checklist (tests, lint, changelog)

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Questions?

Open an issue or discussion.

— Furox-Art + contributors
