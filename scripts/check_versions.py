"""Check that every published package declares one consistent version.

    python scripts/check_versions.py                          # all packages, exit 1 on a mismatch
    python scripts/check_versions.py --tag datashader-js-v0.1.0   # also: the tag names that version

Each package's version is read from every place that states it (manifests, lockfiles, the
runtime __version__, sibling dependency pins). Packages are released independently, so their
versions may differ from each other; only the statements about one package must agree.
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


def crate_version(crate):
    pkg = toml(f"crates/{crate}/Cargo.toml")["package"]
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
    for crate in ("datashader-core", "datashader-metal", "datashader-wasm"):
        rows = [(f"crates/{crate}/Cargo.toml", crate_version(crate))]
        rows += [("Cargo.lock", v) for v in cargo_lock(crate)]
        if crate in ws_deps:
            rows.append(("Cargo.toml [workspace.dependencies]", ws_deps[crate]["version"]))
        out[f"crate {crate}"] = rows

    wasm = jsonf("crates/datashader-wasm/package.json")
    js = jsonf("js/datashader-js/package.json")
    out["npm datashader-wasm"] = [
        ("crates/datashader-wasm/package.json", wasm["version"]),
        ("package-lock.json", npm_lock["crates/datashader-wasm"]["version"]),
        ("js/datashader-js/package.json dependency", pin(js["dependencies"]["datashader-wasm"])),
    ]
    ext = jsonf("python/datashader-bokeh/extension/package.json")
    out["npm datashader-js"] = [
        ("js/datashader-js/package.json", js["version"]),
        ("package-lock.json", npm_lock["js/datashader-js"]["version"]),
        ("datashader-bokeh extension dependency", pin(ext["dependencies"]["datashader-js"])),
    ]

    # datashader-rs takes its version from the datashader-py crate (maturin, dynamic version).
    pyproject = toml("crates/datashader-py/pyproject.toml")["project"]
    rs = [("crates/datashader-py/Cargo.toml", crate_version("datashader-py"))]
    rs += [("Cargo.lock", v) for v in cargo_lock("datashader-py")]
    if "version" in pyproject:
        rs.append(("crates/datashader-py/pyproject.toml", pyproject["version"]))
    out["pypi datashader-rs"] = rs

    init = (ROOT / "python/datashader-bokeh/src/datashader_bokeh/__init__.py").read_text()
    m = re.search(r'^__version__ = "([^"]+)"', init, re.M)
    out["pypi datashader-bokeh"] = [
        ("python/datashader-bokeh/pyproject.toml", toml("python/datashader-bokeh/pyproject.toml")["project"]["version"]),
        ("datashader_bokeh.__version__", m.group(1) if m else "missing"),
        ("python/datashader-bokeh/extension/package.json", ext["version"]),
    ]
    return out


# Tag prefix -> the packages that tag releases (datashader-wasm goes to crates.io and npm).
TAGS = {
    "datashader-core": ["crate datashader-core"],
    "datashader-metal": ["crate datashader-metal"],
    "datashader-wasm": ["crate datashader-wasm", "npm datashader-wasm"],
    "datashader-js": ["npm datashader-js"],
    "datashader-rs": ["pypi datashader-rs"],
    "datashader-bokeh": ["pypi datashader-bokeh"],
}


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

    if args.tag:
        tag = args.tag.removeprefix("refs/tags/")
        m = re.fullmatch(r"(datashader-[a-z]+)-v(\d+\.\d+\.\d+(?:-[\w.]+)?)", tag)
        if not m or m.group(1) not in TAGS:
            print(f"MISMATCH tag {tag!r} is not <package>-v<version> for one of {sorted(TAGS)}")
            return 1
        prefix, version = m.groups()
        for package in TAGS[prefix]:
            match = versions[package] == version
            ok &= match
            print(f"{'ok' if match else 'MISMATCH':8} tag {tag} -> {package} {versions[package]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
