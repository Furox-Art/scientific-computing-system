<h1 align="center">scientific-computing-system</h1>

<p align="center"><b>A pure-Python computational science platform for numerical methods, modeling, validation, uncertainty, scientific workflows, dimensional analysis, and reproducible research.</b></p>

<p align="center">
  <a href="https://pypi.org/project/scientific-computing-system/"><img src="https://img.shields.io/pypi/v/scientific-computing-system.svg" alt="PyPI version"></a>
  <a href="https://www.npmjs.com/package/scientific-computing-system"><img src="https://img.shields.io/npm/v/scientific-computing-system.svg" alt="npm version"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11+-green.svg" alt="Python 3.11+"></a>
  <a href="https://codecov.io/gh/Furox-Art/scientific-computing-system"><img src="https://codecov.io/gh/Furox-Art/scientific-computing-system/branch/main/graph/badge.svg" alt="codecov"></a>
  <a href="https://github.com/Furox-Art/scientific-computing-system/actions/workflows/tests.yml"><img src="https://github.com/Furox-Art/scientific-computing-system/actions/workflows/tests.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://furox-art.github.io/scientific-computing-system/"><img src="https://img.shields.io/badge/docs-mkdocs-teal.svg" alt="Docs"></a>
  <a href="https://github.com/Furox-Art/scientific-computing-system/releases"><img src="https://img.shields.io/github/v/release/Furox-Art/scientific-computing-system.svg" alt="GitHub release"></a>
</p>

<p align="center">
  <b>Docs</b> ·
  <a href="https://furox-art.github.io/scientific-computing-system/getting-started/">Getting Started</a> ·
  <a href="https://furox-art.github.io/scientific-computing-system/api/">API Reference</a> ·
  <a href="https://furox-art.github.io/scientific-computing-system/cookbook/">Cookbook</a> ·
  <a href="https://furox-art.github.io/scientific-computing-system/benchmarks/">Benchmarks</a> ·
  <b>Project</b> ·
  <a href="https://github.com/Furox-Art/scientific-computing-system/blob/main/CHANGELOG.md">Changelog</a> ·
  <a href="https://github.com/Furox-Art/scientific-computing-system/blob/main/CONTRIBUTING.md">Contributing</a> ·
  <a href="https://github.com/Furox-Art/scientific-computing-system/blob/main/SECURITY.md">Security</a> ·
  <a href="https://github.com/Furox-Art/scientific-computing-system/blob/main/CODE_OF_CONDUCT.md">Code of Conduct</a> ·
  <a href="https://github.com/Furox-Art/scientific-computing-system/blob/main/CITATION.cff">Citation</a> ·
  <a href="https://github.com/Furox-Art/scientific-computing-system/blob/main/paper.md">Paper (JOSS)</a> ·
  <a href="https://github.com/Furox-Art/scientific-computing-system/discussions">Discussions</a> ·
  <a href="https://github.com/Furox-Art/scientific-computing-system/issues">Issues</a>
</p>

I wrote this because NumPy and SciPy are incredible, but they're also 20 years old and carry two decades of design decisions that don't always make sense anymore.

Download counts: [PyPI stats](https://pypi.org/project/scientific-computing-system/)

This is a from-scratch rethinking of what scientific computing in Python could look like if we started today. No C extensions, no Fortran legacy, no dependency hell. Just Python, type hints, and algorithms that are actually readable.

The import name is **`cds`** (the distribution is `scientific-computing-system`). The zero-dependency core needs nothing but the standard library. The sibling NumPy build of this work is [`scientific-computing-system-2.0`](https://github.com/Furox-Art/scientific-computing-system-2.0); related projects are listed in [docs/related.md](docs/related.md).

## Install

| Channel | Command | What you get |
|---|---|---|
| **PyPI** (the library) | `pip install scientific-computing-system` | The actual Python package. Zero runtime dependencies. This is what you want. |
| **npm** (a launcher shim) | `npm i -g scientific-computing-system` | Installs the `scs` command, a thin Node wrapper that runs `python -m cds`. It ships no Python and needs the Python distribution installed so that `python -m cds` resolves. |

At the time of writing (2026-12-05), both registries' latest version is 2.2.30,
but their 2.2.x histories differ and the two channels are **not** equally
verifiable:

- **PyPI** — carries a **PEP 740 provenance attestation** (Sigstore-signed,
  binding the file digest to the publishing workflow). Verified on 2.2.3,
  2.2.4, 2.2.5, 2.2.6, 2.2.8, 2.2.11, 2.2.12, 2.2.13, 2.2.14, 2.2.15 and
  2.2.17 through 2.2.30. The 2.2.7 wheel and sdist return 404 from the
  per-file provenance endpoint, so "every release since attestations were
  enabled" would be false; 2.2.16 was never published.
- **npm** — carries a **Sigstore attestation as of 2.2.3**, minted by npm's
  OIDC trusted publisher (the registry serves both an npm publish attestation
  and a SLSA provenance v1 bundle for that tarball). 1.0.0 through 2.2.2
  predate the publisher registration and have none, so pin 2.2.3 or newer. npm
  has no 2.2.7, 2.2.8, 2.2.11 or 2.2.16 at all: its 2.2.x line is 2.2.0
  through 2.2.6, 2.2.12 through 2.2.15, and 2.2.17 through 2.2.30, so the
  latest versions match while the histories do not. npm also exposes
  `dist.integrity` (sha512), which is a content pin, not proof of origin, and
  `dist.signatures`, which is npm's registry transport signature, not build
  provenance.

Prefer PyPI if you need an attestation for a version older than 2.2.3.
[SECURITY.md](SECURITY.md#distribution-channels-and-provenance) has the
per-channel table, the published digests to pin, the commands to verify them,
and what to register to close the npm gap.

## What's inside

`src/cds/` holds **34 subpackages** (including the `cds.cli` entry point) plus
the top-level public modules `causal.py` and `sensitivity.py` — 35 public
feature modules in all — exporting **507 callables** (343 functions, 164 classes; 528 names in `__all__` including constants),
all pure standard library.
`tests/test_readme_surface.py` derives these numbers from the package, so they
cannot drift silently.

| Area | Modules | What you get |
|---|---|---|
| Core models | `cds.core` | Shared `Domain`, `Hypothesis`, `HypothesisStatus` types |
| Linear algebra & calculus | `cds.math_utils`, `cds.interpolate` | SVD, QR, Cholesky, LU, power iteration, derivatives, integrals |
| ODE / PDE | `cds.diffeq`, `cds.pde` | Euler, RK4, adaptive RK45 (scalar + systems), implicit stiff methods, symplectic integrators; 1-D heat & wave equations |
| Quadrature | `cds.numerical_integration` | Trapezoid, Simpson 1/3 & 3/8, Romberg, Gauss-Legendre, adaptive Simpson, 2-D tensor rules |
| Optimization | `cds.optimization` | Gradient descent, Newton, Adam, Nelder-Mead, annealing, constrained search |
| Statistics | `cds.stats`, `cds.probability`, `cds.bayes` | Descriptive stats, regression, t/chi-square/ANOVA, effect sizes, nonparametric ranks, time series, multiple testing, Bayesian conjugate updates |
| Monte Carlo | `cds.montecarlo` | π estimation, Monte-Carlo integration, random walks |
| Machine learning | `cds.ml` | MLP, k-NN, k-means, CART, random forest, boosting, PCA (educational, not production) |
| Signal processing | `cds.signals`, `cds.wavelets` | DFT/FFT/IFFT, convolution, Butterworth design, STFT, Haar DWT |
| Quantum | `cds.quantum` | Single & multi-qubit state-vector circuits, Bell/GHZ states, entanglement |
| Graphs | `cds.graph` | BFS, DFS, Dijkstra shortest paths, Kruskal MST, topological sort, cycle detection |
| Scientific domains | `cds.scientific`, `cds.genetics`, `cds.fractals`, `cds.infotheory` | Physical constants & formulas, DNA analysis & alignment, fractal sets, entropy/divergence/mutual information |
| Symbolic modeling | `cds.modeling` | Expression trees, symbolic differentiation, LaTeX export, `MathModel` systems, root finding, fitting |
| Uncertainty & sensitivity | `cds.uncertainty`, `cds.sensitivity` | Analytic + correlated Monte-Carlo propagation, local & variance-based global sensitivity, identifiability |
| Validation & causality | `cds.validation`, `cds.causal` | Cross-method checks, drift/OOD reports, assumption-gated causal estimators |
| Units | `cds.units` | SI quantities, conversions, dimensional compatibility checks |
| Workflow & provenance | `cds.workflow`, `cds.provenance` | Approval-gated orchestration, run manifests, hashes, checkpoints |
| Data | `cds.data_analysis`, `cds.data_io` | CSV/tabular analysis, streaming I/O, optional HDF5/NetCDF |
| Knowledge & hypothesis | `cds.knowledge`, `cds.hypothesis` | Concept graphs, research notes, structured hypothesis generation & evaluation |
| NLP (educational) | `cds.nlp` | BPE, embeddings, attention, autograd, MiniGPT |
| Plotting | `cds.plot` | Optional matplotlib helpers (`[plot]` extra) |
| Backend adapters | `cds.tools` | Lazy discovery for NumPy/SciPy/statsmodels/scikit-learn/SymPy/Z3 |

The authoritative per-module list is the [API reference](https://furox-art.github.io/scientific-computing-system/api/).

!!! note "`cds modules` is exhaustive"
    `cds modules` prints 35 entries — the full public feature-module catalog,
    the same set as the area table above. Use the [API reference](https://furox-art.github.io/scientific-computing-system/api/)
    or `src/cds/` for per-module detail.

### Runnable examples and the dashboard

- **[`examples/`](examples/)** — 35 runnable scripts and notebooks (32 `.py`, 3
  `.ipynb`), each self-contained and dependency-free unless noted. Examples
  accompany the tutorial pages in the docs.
- **[`dashboard/app.py`](dashboard/app.py)** — a Streamlit dashboard:
  `cds dashboard`, or `pip install "scientific-computing-system[dashboard]"`.

## Quick Start

```bash
pip install scientific-computing-system
```

```python
from cds.math_utils import svd
from cds.diffeq import solve_system
from cds.stats import linear_regression

# 1. SVD — result is an SVDResult, not a tuple
result = svd([[1.0, 2.0], [3.0, 4.0]])
print("singular_values =", [round(v, 6) for v in result.singular_values])


# 2. Damped harmonic oscillator: y'' = -y - 0.1 y'
def rhs(t, y):
    return [y[1], -y[0] - 0.1 * y[1]]


t, y = solve_system(rhs, 0.0, [1.0, 0.0], 50.0, dt=0.01)
print("final t =", round(t[-1], 2), "| final y =", [round(v, 8) for v in y[-1]])

# 3. Least-squares line fit
fit = linear_regression([1.0, 2.0, 3.0, 4.0, 5.0], [2.1, 3.9, 6.2, 7.8, 10.1])
print(f"slope = {fit.slope:.4f} | intercept = {fit.intercept:.4f} | r^2 = {fit.r_squared:.4f}")
```

Real output (executed verbatim; pasted from an actual run):

```text
singular_values = [5.464986, 0.365966]
final t = 50.0 | final y = [0.07638443, 0.0264785]
slope = 1.9900 | intercept = 0.0500 | r^2 = 0.9973
```

## CLI

The package installs a `cds` command with 13 subcommands:

| Command | Purpose |
|---|---|
| `cds --help` | Full command list |
| `cds modules` | Full module catalog (see the caveat above) |
| `cds info` | Version, CI status, test and architecture summary |
| `cds version` | Show the installed version |
| `cds constants` | Table of physical constants |
| `cds calc <formula>` | Quick physics calculation (`ke`, `gravity`, `wave`, `gas`); interactive prompt when no formula is given |
| `cds stats <numbers>` | Descriptive statistics for a comma-separated list |
| `cds sample <dist>` | Draw samples (`uniform`, `gaussian`, `exponential`, `poisson`; `-n`, `--seed`, `--a`/`--b`, `--mu`/`--sigma`, `--lam`) |
| `cds integrate <fn>` | Integrate a built-in function (`sin`, `cos`, `exp`, `x2`, `unit`) over `[a, b]` (`--a`/`--b`, `-n`, `--method {simpson,trap}`) |
| `cds hypothesis <q>` | Generate scientific hypotheses for a question (`--domain`, `--num`, `--output`) |
| `cds prompt <question>` | Prompt text for a custom hypothesis generator (`--show-prompt`, `--dry-run`) |
| `cds benchmark` | Print how to run the built-in benchmarks |
| `cds plot <numbers>` | ASCII plot, or PNG with `--file` when `[plot]` is installed (`--kind {series,hist,acf}`, `--title`) |
| `cds dashboard` | Launch the Streamlit dashboard (needs `[dashboard]`) |

```console
$ cds --version
System version 2.2.30
$ cds constants        # physical constants table
```

`cds integrate` requires finite `--a` and `--b`. Nonfinite results and arithmetic
overflow are reported as `Error` with exit code 1, not successful integrals.
The trapezoid and Simpson 1/3 rules scale each weighted contribution before
streaming it into `math.fsum`, avoiding overflow from an unscaled sum of large
finite samples. This is not arbitrary-precision integration: grid arithmetic,
scaled contributions and summation remain limited by floating-point range.

**Exit codes:** `0` — the command completed and produced its output; `1` —
the command was understood but could not be carried out (for example
`cds calc <unknown-formula>`, an invalid number, or a missing dashboard
script); `2` — the command line was rejected by the argument parser (unknown
subcommand, missing required argument, or a bad `choices=` value such as
`--method`); `3` — an optional extra is not installed (for example
`cds plot --file` without `[plot]`, or `cds dashboard` without `[dashboard]`).

## Optional extras

**Prerequisites:** Python 3.11-3.13 on Linux, Windows, or macOS for the tested matrix; the npm launcher needs Node >= 18.

The core is zero-dependency. The `[all]` extra bundles the five optional backends below; `dev`, `docs`, `test`, `property`, and `promo` are contributor-facing extras (see `pyproject.toml`). Everything below is opt-in:

```bash
pip install "scientific-computing-system[scientific]"  # NumPy, SciPy, statsmodels, scikit-learn, SymPy, Z3
pip install "scientific-computing-system[io]"          # HDF5 + NetCDF
pip install "scientific-computing-system[plot]"        # matplotlib
pip install "scientific-computing-system[pandas]"      # DataFrame bridge: cds.data_analysis.pandas_io
pip install "scientific-computing-system[dashboard]"   # Streamlit dashboard
```

## The catch

Pure Python is slower than NumPy on dense numerics: the committed benchmark
artifact records 100×100 matrix multiplication at 0.0696 s against NumPy's
0.000060 s, about **1155× slower**. Those numbers are from one CI run whose
platform, CPU, and library versions were not recorded, so treat them as
order-of-magnitude only — [docs/benchmarks.md](docs/benchmarks.md) states exactly
what that artifact does and does not support, and
[docs/why-pure-python.md](docs/why-pure-python.md) covers when to reach for
NumPy or the 2.0 build instead.

## Contributing

```bash
pip install -e ".[test,dev,docs,pandas,plot,property,io]" "hatchling==1.33.0"
pytest            # CI also enforces 100% blended coverage (statement + branch)
mkdocs serve      # docs at http://127.0.0.1:8000/
```

That is the same environment CI installs, and it is the smallest one that
passes the full suite: `tests/conftest.py` counts every skipped test as a
failure, so the optional backends the suite exercises (matplotlib, pandas,
h5py/netCDF4, Hypothesis) must be present, and `hatchling` is required by the
editable install and the release-toolchain tests. `.[all]` adds the dashboard
and the scientific backends on top.

Issues and PRs welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Releasing

Releases are automated; there is no manual upload step. A release starts when a
version bump lands on `main` and CI passes (if the tree version is not on PyPI
yet, a self-healing release also triggers on that commit).

- **PyPI — `release.yml` (`Release`)** is the single publish authority for PyPI
  and GitHub release metadata. It is triggered by `workflow_run` when the `CI`
  workflow completes, and proceeds only for a successful push run on `main` of
  this repository. It binds to that exact CI-tested commit, re-runs the
  version-discipline and lockstep guards, builds the sdist and wheel with a
  hash-locked toolchain, validates and smoke-tests the artifacts, attests build
  provenance, publishes with `pypa/gh-action-pypi-publish` (Trusted Publishing,
  `id-token: write`), creates the immutable `v<version>` tag, and creates a
  metadata-only GitHub Release. Its `workflow_dispatch` is a tag-only recovery
  path: it never publishes — it tags a version that is already on PyPI and
  creates the GitHub Release the post-publish step may have missed, and fails
  closed for an unpublished version.
- **npm — `npm-publish.yml` (`npm Publish`)** is the sole npm publish authority.
  It runs when `Release` completes and proceeds only if that run's PyPI publish
  job succeeded, and every path requires the exact version to already exist on
  PyPI. The default is OIDC trusted publishing with `--provenance`;
  `use_token_fallback=true` is a break-glass token mode that publishes without
  provenance. It also accepts manual `workflow_dispatch` runs and `v*` tag pushes.
- **`sign-release.yml`** attaches a source archive plus a keyless cosign
  `.sigstore` bundle to the GitHub Release the publish workflow already created.
- **`pypi-release-policy.yml`** enforces the distribution-free GitHub Release
  policy: it removes forbidden wheel/sdist assets from a matching release and
  verifies the public PyPI state, reading only the public PyPI JSON API. It runs after the `Release` workflow completes, on pushes touching the release workflows or integrity script, and via manual dispatch.
- **`changelog.yml`** is manual-only: it regenerates `CHANGELOG.md` with
  git-cliff for a given tag and opens or updates a single PR on the fixed
  branch `chore/changelog-regen` for review. The PR is opened only when `BOT_APP_ID` is configured and `CHANGELOG.md` actually changed.

## Related projects

Part of the Furox scientific-computing portfolio: independently versioned projects that pair agent-facing interfaces (MCP servers and Agent Skills) with deterministic, fail-closed verification.

- [scientific-computing-system-2.0](https://github.com/Furox-Art/scientific-computing-system-2.0) — NumPy/SciPy/pandas build with replayable fit records.
- [scientific-toolkit](https://github.com/Furox-Art/scientific-toolkit) — MCP gateway over nine research tools.
- [axiomize](https://github.com/Furox-Art/axiomize) — unit-checked modeling engine with SBML, CellML and Modelica export.
- [axiomize-quantum-skills-2.0](https://github.com/Furox-Art/axiomize-quantum-skills-2.0) — modeling engine plus quantum-inspired reasoning bundle.
- [quantum-reasoning-skill](https://github.com/Furox-Art/quantum-reasoning-skill) — agent skill that keeps competing hypotheses alive.
- [plan-auditor](https://github.com/Furox-Art/plan-auditor) — evidence-based completion gate for coding agents.
- [nomosguard](https://github.com/Furox-Art/evidence-ledger-policy-gate) — deterministic security decision layer with a hash-chained ledger.
- [eq-layer](https://github.com/Furox-Art/eq-layer) — interaction-policy layer that decides how an agent speaks.
- [literature-evidence-mcp](https://github.com/Furox-Art/literature-evidence-mcp) — literature MCP server with a hash-chained evidence ledger.
- [repocraft](https://github.com/Furox-Art/deterministic-recipe-scaffolder) — byte-deterministic project scaffolding.

## License

MIT — see [LICENSE](LICENSE).

Cite via [`CITATION.cff`](CITATION.cff). [`codemeta.json`](codemeta.json) carries
the same metadata in codemeta form, and [`paper.md`](paper.md) /
[`paper.bib`](paper.bib) are the JOSS manuscript.
