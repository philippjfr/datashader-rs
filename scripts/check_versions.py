"""Check that every published package declares one consistent version.

    python scripts/check_versions.py                          # all packages, exit 1 on a mismatch
    python scripts/check_versions.py --tag datashader-js-v0.1.0   # also: the tag names that version

Each package's version is read from every place that states it (manifests, lockfiles, the
runtime __version__, sibling dependency pins). Packages are released independently, so their
versions may differ from each other; only the statements about one package must agree.

It also checks that exactly the crates in PUBLISHED_CRATES can be published to crates.io, and
that each package's CHANGELOG.md has a section for its version. With --tag that section must be
dated, not "(unreleased)".
"""

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def toml(path):
    return tomllib.loads((ROOT / path).read_text())


def jsonf(path):
    return json.loads((ROOT / path).read_text())


# The crates released on crates.io. The other workspace members are publish = false:
# datashader-wasm is released on npm only, datashader-rs ships as the datashader-rs wheel,
# datashader-wgpu and datashader-wgsl are compiled into that wheel (and wgsl.js into
# datashader-js), and datashader-cuda is a benchmark reference.
PUBLISHED_CRATES = ("datashader-core",)

CHANGELOGS = {
    "crate datashader-core": "crates/datashader-core/CHANGELOG.md",
    "npm datashader-wasm": "crates/datashader-wasm/CHANGELOG.md",
    "npm datashader-js": "js/datashader-js/CHANGELOG.md",
    "pypi datashader-rs": "python/datashader-rs/CHANGELOG.md",
    "pypi datashader-bokeh": "python/datashader-bokeh/CHANGELOG.md",
}


def crate_version(member):
    path = member if "/" in member else f"crates/{member}"
    pkg = toml(f"{path}/Cargo.toml")["package"]
    version = pkg["version"]
    if isinstance(version, dict) and version.get("workspace"):
        return toml("Cargo.toml")["workspace"]["package"]["version"]
    return version


def pin(spec):
    """The version an npm dependency spec pins; ranges other than ^/~ are not allowed."""
    m = re.fullmatch(r"[\^~]?(\d+\.\d+\.\d+(?:-[\w.]+)?)", spec)
    return m.group(1) if m else f"unsupported spec {spec!r}"


def cargo_lock(name):
    lock = toml("Cargo.lock")
    return [p["version"] for p in lock["package"] if p["name"] == name and "source" not in p]


def statements():
    """{package: [(where, version), ...]}"""
    ws_deps = toml("Cargo.toml")["workspace"]["dependencies"]
    npm_lock = jsonf("package-lock.json")["packages"]
    out = {}
    for crate in PUBLISHED_CRATES:
        member = f"crates/{crate}"
        rows = [(f"{member}/Cargo.toml", crate_version(member))]
        rows += [("Cargo.lock", v) for v in (cargo_lock(crate) or ["missing"])]
        if crate in ws_deps:
            rows.append(("Cargo.toml [workspace.dependencies]", ws_deps[crate]["version"]))
        out[f"crate {crate}"] = rows

    wasm = jsonf("crates/datashader-wasm/package.json")
    js = jsonf("js/datashader-js/package.json")
    out["npm datashader-wasm"] = [
        ("crates/datashader-wasm/package.json", wasm["version"]),
        ("crates/datashader-wasm/Cargo.toml", crate_version("crates/datashader-wasm")),
        *[("Cargo.lock", v) for v in (cargo_lock("datashader-wasm") or ["missing"])],
        ("package-lock.json", npm_lock["crates/datashader-wasm"]["version"]),
        ("js/datashader-js/package.json dependency", pin(js["dependencies"]["@holoviz/datashader-wasm"])),
    ]
    ext = jsonf("python/datashader-bokeh/extension/package.json")
    out["npm datashader-js"] = [
        ("js/datashader-js/package.json", js["version"]),
        ("package-lock.json", npm_lock["js/datashader-js"]["version"]),
        ("datashader-bokeh extension dependency", pin(ext["dependencies"]["@holoviz/datashader-js"])),
    ]

    # datashader-rs takes its version from the python/datashader-rs crate (maturin, dynamic version).
    pyproject = toml("python/datashader-rs/pyproject.toml")["project"]
    rs = [("python/datashader-rs/Cargo.toml", crate_version("python/datashader-rs"))]
    rs += [("Cargo.lock", v) for v in (cargo_lock("datashader-rs") or ["missing"])]
    if "version" in pyproject:
        rs.append(("python/datashader-rs/pyproject.toml", pyproject["version"]))
    out["pypi datashader-rs"] = rs

    init = (ROOT / "python/datashader-bokeh/src/datashader_bokeh/__init__.py").read_text()
    m = re.search(r'^__version__ = "([^"]+)"', init, re.M)
    out["pypi datashader-bokeh"] = [
        (
            "python/datashader-bokeh/pyproject.toml",
            toml("python/datashader-bokeh/pyproject.toml")["project"]["version"],
        ),
        ("datashader_bokeh.__version__", m.group(1) if m else "missing"),
        ("python/datashader-bokeh/extension/package.json", ext["version"]),
    ]
    return out


# Tag prefix -> the packages that tag releases.
TAGS = {
    "datashader-core": ["crate datashader-core"],
    "datashader-wasm": ["npm datashader-wasm"],
    "datashader-js": ["npm datashader-js"],
    "datashader-rs": ["pypi datashader-rs"],
    "datashader-bokeh": ["pypi datashader-bokeh"],
}


def publish_flags():
    """Problems with which workspace members cargo would publish."""
    problems = []
    for member in toml("Cargo.toml")["workspace"]["members"]:
        name = toml(f"{member}/Cargo.toml")["package"]["name"]
        publishable = toml(f"{member}/Cargo.toml")["package"].get("publish", True) is not False
        if publishable != (name in PUBLISHED_CRATES):
            want = "publishable" if name in PUBLISHED_CRATES else "publish = false"
            problems.append(f"{member}/Cargo.toml should be {want}")
    return problems


def changelog_section(path, version):
    """The heading of the section for ``version`` in a CHANGELOG, or a problem description."""
    text = (ROOT / path).read_text()
    if re.search(r"^(<<<<<<<|=======|>>>>>>>)", text, re.MULTILINE):
        return None, f"{path} has merge conflict markers"
    m = re.search(rf"^## {re.escape(version)}\b(.*)$", text, re.MULTILINE)
    if not m:
        return None, f"{path} has no section '## {version}'"
    return m.group(1).strip(), None


# Matches both semver prereleases (0.3.0-rc.1) and PEP 440 prereleases (0.3.0rc1, 0.3.0.dev1).
TAG_RE = re.compile(r"(datashader-[a-z]+)-v(\d+\.\d+\.\d+(?:[-.]?[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?)")


def parse_tag(tag):
    """Return ``(package_prefix, version)`` for a release tag, or None if invalid."""
    m = TAG_RE.fullmatch(tag.removeprefix("refs/tags/"))
    if not m or m.group(1) not in TAGS:
        return None
    return m.group(1), m.group(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", help="a release tag such as datashader-js-v0.1.0 (refs/tags/ allowed)")
    args = parser.parse_args()

    ok = True
    versions = {}
    for package, rows in statements().items():
        found = {v for _, v in rows}
        versions[package] = rows[0][1]
        status = "ok" if len(found) == 1 else "MISMATCH"
        ok &= len(found) == 1
        print(f"{status:8} {package:24} {rows[0][1]}")
        if len(found) > 1:
            for where, v in rows:
                print(f"{'':8}   {v:12} {where}")

    for problem in publish_flags():
        ok = False
        print(f"MISMATCH {problem}")

    released = None
    if args.tag:
        m = re.fullmatch(r"(datashader-[a-z]+)-v.*", args.tag.removeprefix("refs/tags/"))
        released = set(TAGS.get(m.group(1), [])) if m else set()
    for package, path in CHANGELOGS.items():
        heading, problem = changelog_section(path, versions[package])
        if problem is None and package in (released or ()) and "unreleased" in heading:
            problem = f"{path} still marks {versions[package]} as {heading}; date it before tagging"
        if problem:
            ok = False
            print(f"MISMATCH {problem}")

    if args.tag:
        tag = args.tag.removeprefix("refs/tags/")
        parsed = parse_tag(tag)
        if not parsed:
            print(f"MISMATCH tag {tag!r} is not <package>-v<version> for one of {sorted(TAGS)}")
            return 1
        prefix, version = parsed
        for package in TAGS[prefix]:
            match = versions[package] == version
            ok &= match
            print(f"{'ok' if match else 'MISMATCH':8} tag {tag} -> {package} {versions[package]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
