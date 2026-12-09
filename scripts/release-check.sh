#!/bin/bash
# usage: scripts/release-check.sh [--allow-dirty]
# Every local release dry run in one go: version consistency, cargo publish --dry-run for the
# crates, npm pack --dry-run for both npm packages, the datashader-rs wheel and sdist and the
# datashader-bokeh sdist and wheel with twine check, an import of the built wheel, and the
# cdn.holoviz.org upload of the npm packages and the BokehJS extension (listed, not uploaded).
# Artifacts go to dist/. Publishes nothing.
set -euo pipefail
cd "$(dirname "$0")/.."

dirty=()
if [[ "${1:-}" == "--allow-dirty" ]]; then dirty=(--allow-dirty); fi

step() { printf '\n==> %s\n' "$*"; }

step "versions"
pixi run -e rust python scripts/check_versions.py

step "crates.io: datashader-core, datashader-wasm"
pixi run -e rust cargo publish --workspace --dry-run "${dirty[@]+"${dirty[@]}"}"

step "npm: datashader-wasm, datashader-js (prepack builds them)"
pixi run -e js npm ci --no-audit --no-fund
pixi run -e js npm pack --dry-run --workspace datashader-wasm
pixi run -e js npm pack --dry-run --workspace datashader-js

step "PyPI: datashader-rs wheel and sdist"
rm -rf dist/datashader-rs
pixi run -e rust maturin build --release -m crates/datashader-py/Cargo.toml --out dist/datashader-rs
pixi run -e rust maturin sdist -m crates/datashader-py/Cargo.toml --out dist/datashader-rs
# The sdist is what pip builds on platforms without a wheel, so it has to build on its own.
pixi run -e rust pip wheel --no-deps --no-build-isolation -w dist/datashader-rs/from-sdist dist/datashader-rs/*.tar.gz
pixi run -e rust twine check --strict dist/datashader-rs/*.whl dist/datashader-rs/*.tar.gz
# Import the wheel itself, not the development install in the pixi environment.
unpacked=$(mktemp -d)
trap 'rm -rf "$unpacked"' EXIT
pixi run -e rust python -m zipfile -e dist/datashader-rs/*.whl "$unpacked"
pixi run -e rust python scripts/smoke_wheel.py "$unpacked"

step "PyPI: datashader-bokeh sdist and wheel"
pixi run -e bokeh dist-bokeh

step "cdn.holoviz.org: datashader-wasm, datashader-js, datashader-bokeh (files and keys, no upload)"
pixi run -e rust python -m pytest tests/test_cdn.py -q -p no:cacheprovider
rm -rf dist/npm dist/cdn
mkdir -p dist/npm
for pkg in datashader-wasm datashader-js; do
  # Packs the files the npm pack --dry-run above built.
  pixi run -e js npm pack --ignore-scripts --workspace "$pkg" --pack-destination dist/npm
  pixi run -e rust python scripts/cdn.py stage "$pkg" dist/npm/"$pkg"-*.tgz --out dist/cdn
done
pixi run -e rust python scripts/cdn.py stage datashader-bokeh dist/datashader-bokeh/datashader_bokeh-*.whl --out dist/cdn
pixi run -e rust python scripts/cdn.py upload dist/cdn --dry-run

step "release-check passed"
ls -l dist/datashader-rs dist/datashader-bokeh dist/npm
