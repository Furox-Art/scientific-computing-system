"""The README's registry-version prose is a locked version surface.

``README.md`` states which release both registries currently serve, and
``docs/related.md`` states which npm release is attested. Both sentences are
hand-written prose, and neither was covered by ``scripts/check_version_lockstep.py``
or by any test, so they drifted: the package had moved to 2.2.28 while the README
still said "both registries' latest version is 2.2.27" and ``docs/related.md``
still named ``2.2.21`` as the current npm release. The README contradicted
itself in the same file -- the CLI example a few lines below prints
``System version 2.2.28``.

The registry *histories* around those sentences are time-stamped observations
(``2.2.7`` returning 404, npm having no ``2.2.8``) and are deliberately left
alone: they are not derivable from the repository. What *is* derivable is the
upper bound of each version range and the "current release" claims, because the
release process ships exactly the version declared in ``pyproject.toml``. Those
are pinned here.

No network access is used. The tests compare prose against the declared package
version, which is a repository fact.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
RELATED = ROOT / "docs" / "related.md"
PYPROJECT = ROOT / "pyproject.toml"

#: "both registries' latest version is 2.2.28"
REGISTRY_LATEST = re.compile(r"both registries' latest version is (\d+\.\d+\.\d+)")
#: "... 2.2.17 through 2.2.28." -- the upper bound of an attested range.
ATTESTED_THROUGH = re.compile(r"through (\d+\.\d+\.\d+)")
#: "current npm release, `2.2.28`" -- the sentence wraps after "The" in the
#: admonition body, so the pattern must not require a leading "The ".
CURRENT_NPM_RELEASE = re.compile(r"current\s+npm\s+release,\s*`(\d+\.\d+\.\d+)`")


def _declared_version() -> str:
    payload = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    project = payload["project"]
    assert isinstance(project, dict)
    version = project["version"]
    assert isinstance(version, str)
    return version


def test_readme_registry_latest_version_matches_the_package_version() -> None:
    """The README's "latest version on both registries" must be the shipped version."""
    version = _declared_version()
    match = REGISTRY_LATEST.search(README.read_text(encoding="utf-8"))
    assert match is not None, "README.md no longer states the registries' latest version"
    assert match.group(1) == version, (
        f"README.md says both registries' latest version is {match.group(1)} but "
        f"pyproject.toml declares {version}"
    )


def test_readme_attested_range_covers_the_package_version() -> None:
    """The shipped version must be inside an attested range the README states.

    Only the *newest* bound is checked. The README's older ranges (``1.0.0
    through 2.2.2``, ``2.2.0 through 2.2.6``) are historical observations about
    the registries and are not derivable from the repository, so they are left
    alone.
    """
    version = _declared_version()
    upper_bounds = ATTESTED_THROUGH.findall(README.read_text(encoding="utf-8"))
    assert upper_bounds, "README.md no longer states any 'through <version>' range"
    assert version in upper_bounds, (
        f"README.md states attestation ranges ending at {sorted(set(upper_bounds))}; "
        f"none ends at the shipped version {version}"
    )


def test_related_doc_current_npm_release_matches_the_package_version() -> None:
    """docs/related.md must not name an older release as the current npm release."""
    version = _declared_version()
    match = CURRENT_NPM_RELEASE.search(RELATED.read_text(encoding="utf-8"))
    assert match is not None, "docs/related.md no longer names a current npm release"
    assert match.group(1) == version, (
        f"docs/related.md calls {match.group(1)} the current npm release but "
        f"pyproject.toml declares {version}"
    )
