# Related projects

This documentation site is the front door. The other public repositories are not additional numerical libraries.

| Repository | What it is | PyPI | npm |
|---|---|---|---|
| [scientific-computing-system](https://github.com/Furox-Art/scientific-computing-system) | This package. Pure Python, no runtime dependencies. | `pip install scientific-computing-system` | `npm i -g scientific-computing-system` — Node launcher shim, needs the PyPI package too |
| [scientific-computing-system-2.0](https://github.com/Furox-Art/scientific-computing-system-2.0) | The same work on NumPy, SciPy, pandas, and matplotlib. | `pip install scientific-computing-system-2.0` | published on npm |
| [axiomize](https://github.com/Furox-Art/axiomize) | Versioned models with units and SBML, CellML, and Modelica export. MCP server: `axiomize mcp`. | `pip install axiomize` | published on npm |
| [axiomize-quantum-skills-2.0](https://github.com/Furox-Art/axiomize-quantum-skills-2.0) | axiomize and the reasoning skill shipped together. Not a separate product. | Prefer the two repositories above. | Prefer the two repositories above. |
| [quantum-reasoning-skill](https://github.com/Furox-Art/quantum-reasoning-skill) | Agent skill. Copy `SKILL.md`. No published accuracy claim. | `pip install quantum-reasoning-skill` | published on npm |
| [plan-auditor](https://github.com/Furox-Art/plan-auditor) | Fail-closed check for AI coding plans. Also a GitHub Action. | `pip install plan-auditor` | published on npm |
| [scientific-toolkit](https://github.com/Furox-Art/scientific-toolkit) | MCP gateway over nine research tools. | `pip install scientific-toolkit` | published on npm |
| [nomosguard](https://github.com/Furox-Art/evidence-ledger-policy-gate) | Deterministic security decision layer with a hash-chained ledger. | `pip install evidence-ledger-policy-gate` | published on npm |
| [eq-layer](https://github.com/Furox-Art/eq-layer) | Interaction-policy layer that decides how an agent speaks. | `pip install eq-layer` | published on npm |
| [literature-evidence-mcp](https://github.com/Furox-Art/literature-evidence-mcp) | Literature MCP server with a hash-chained evidence ledger. | `pip install literature-evidence-mcp` | published on npm |
| [repocraft](https://github.com/Furox-Art/deterministic-recipe-scaffolder) | Byte-deterministic project scaffolding. | `pip install deterministic-recipe-scaffolder` | published on npm |

All six names are published on npm as of this writing. The npm channel is the
real distribution path for each; for the two `*-2.0` names check the package
page for which artifact a given version corresponds to.

!!! note "npm and PyPI histories differ for this project"
    For `scientific-computing-system` specifically, PyPI releases carry PEP 740
    provenance and npm releases carry attestations from `2.2.3` onward. npm
    `1.0.0` through `2.2.2` have none, and neither registry attests `2.2.7`. The
    current npm release, `2.2.30`, is attested. See
    [SECURITY.md](https://github.com/Furox-Art/scientific-computing-system/blob/main/SECURITY.md#distribution-channels-and-provenance)
    for the details.
