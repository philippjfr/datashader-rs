# Contributing

## Setup

Python, Node and the test dependencies come from [pixi](https://pixi.sh); every command below runs from the repository root. Rust comes from rustup, not from conda, with the wasm32 target and wasm-pack:

```
rustup target add wasm32-unknown-unknown
cargo install wasm-pack        # or a release binary
pixi install
pixi run playwright install chromium
pixi run npm-install           # npm ci for every npm workspace
```

The `default` pixi environment carries the full stack (editable `datashader-bokeh`, `datashader-rs` built into the same environment with `pixi run build`, Panel, Node and Playwright), so local tasks run without `-e`. Two smaller environments (`rust` for Rust crates, `datashader-rs` and `@holoviz/datashader-wasm`; `js` for Node, Playwright, `@holoviz/datashader-js` and benchmarks) exist mainly for lighter CI jobs. `pixi task list` shows all tasks. The lockfile covers linux-64, osx-arm64 and win-64.

## Safety rules

An earlier GPU experiment crashed a development machine without a known cause, so the browser and GPU suites follow a few rules (also in [AGENTS.md](https://github.com/philippjfr/datashader-rs/blob/main/AGENTS.md)):

- Run every browser test, Playwright script or server through `scripts/browser-lock.sh`, which holds one of a few machine-wide slots (3 on Linux, 1 on macOS; `--exclusive` takes all of them, for benchmarks), and wrap anything that could hang in `scripts/to.sh SECONDS cmd...`.
- Run `scripts/check-mem.sh 8` before anything above 1e6 points. Tests stay at or below 5e6 points.
- WGSL kernels use bounded loops only and bounds-check every index.

## Tests

| What | Command |
|---|---|
| Rust fmt, clippy and ruff | `pixi run lint` |
| Rust tests (workspace, core without default features) | `pixi run cargo-test` |
| datashader-core for wasm32 | `pixi run check-wasm` |
| datashader-rs pytest (builds the extension first) | `pixi run test` |
| datashader-wasm: Rust, wasm-bindgen in Node, Node API and parity tests | `pixi run test-wasm` |
| datashader-js build, types, Node tests | `pixi run build-npm`, `typecheck-js`, `test-js-node` |
| datashader-js browser suite | `scripts/browser-lock.sh scripts/to.sh 900 pixi run test-js` |
| Panel example | `scripts/browser-lock.sh scripts/to.sh 900 pixi run test-panel` |
| datashader-bokeh build and browser suite | `scripts/browser-lock.sh scripts/to.sh 900 pixi run test-bokeh` |
| GitHub workflows | `pixi exec -s actionlint -s shellcheck actionlint` |

The browser suites launch headless Chromium with the WebGPU flags for the platform (ANGLE on Metal on macOS, ANGLE on Vulkan with the GPU blocklist ignored on Linux; see `gpu_args` in `tests/browser_utils.py`). Tests that need a WebGPU adapter are marked `gpu` and skip when there is none, and fail when Chromium hands out a software adapter (SwiftShader, llvmpipe) instead of the GPU; `DATASHADER_TEST_SOFTWARE_GPU=1` accepts one. CI runs without a GPU: it sets `DATASHADER_TEST_WEBGPU=0`, which launches Chromium with WebGPU disabled, and deselects `-m "not gpu"`. To reproduce that locally:

```
DATASHADER_TEST_WEBGPU=0 scripts/browser-lock.sh scripts/to.sh 900 pixi run test-js -m "not gpu"
```

## Releasing

Every package is released on its own by pushing a tag `<package>-v<version>`. The release workflow checks that the tag names the version in the package's manifests, builds, tests and publishes:

| Tag | Workflow | Registry |
|---|---|---|
| `datashader-core-v*` | `release-crates.yml` | crates.io |
| `datashader-wasm-v*` | `release-npm.yml` | npm and cdn.holoviz.org |
| `datashader-js-v*` | `release-npm.yml` | npm and cdn.holoviz.org |
| `datashader-rs-v*` | `release-datashader-rs.yml` | PyPI (wheels for Linux x86_64 and aarch64, macOS arm64 and x86_64, Windows x64, and the sdist) |
| `datashader-bokeh-v*` | `release-datashader-bokeh.yml` | PyPI and cdn.holoviz.org |

After the registry publish, `release-cdn.yml` uploads the browser files to the `cdn.holoviz.org` S3 bucket, served at `https://cdn.holoviz.org/<package>/<version>/`: the npm packages' files as `npm pack` packed them for the release (so `dist/datashader.min.mjs` is at the same path as in the npm package), and datashader-bokeh's BokehJS extension from the wheel under `dist/`. `scripts/cdn.py` stages these files without rebuilding, sets each Content-Type and a one-year immutable Cache-Control, and refuses a version that already has files on the CDN. If an upload fails halfway, delete the partial `<package>/<version>/` prefix in the bucket before rerunning the job.

The other crates are `publish = false`: datashader-wasm is released on npm only (Rust users depend on datashader-core), `python/datashader-rs` ships as the datashader-rs PyPI wheel, datashader-wgpu and datashader-wgsl are compiled into it (and datashader-wgsl's kernels into datashader-js as `src/wgsl.js`), and datashader-cuda is a benchmark and parity reference. `scripts/check_versions.py` fails if the publish flags and `PUBLISHED_CRATES` disagree.

### Order

Dependents resolve their siblings from the registry, so release in this order:

1. `datashader-core` on crates.io.
2. `@holoviz/datashader-wasm` on npm before `@holoviz/datashader-js`, which depends on it.
3. `datashader-rs` and `datashader-bokeh` build from the sources in the repository and do not need the others on a registry, but release them after the packages they wrap so the versions line up.

### Steps

1. Bump the version. Every crate carries its own explicit `version`: `datashader-core` in `crates/datashader-core/Cargo.toml` (keep its pin in root `Cargo.toml` `[workspace.dependencies]` in sync), `datashader-rs` in `python/datashader-rs/Cargo.toml` (maturin reads the Python version from it), and `datashader-wasm` in both `crates/datashader-wasm/Cargo.toml` and `crates/datashader-wasm/package.json`; run `cargo update -w` after bumping a crate version to refresh `Cargo.lock`. npm versions are in `crates/datashader-wasm/package.json` and `js/datashader-js/package.json` (and the dependency pins on each other and in `python/datashader-bokeh/extension/package.json`); run `npm install` afterwards to update `package-lock.json`. datashader-bokeh's version is in its `pyproject.toml`, `__init__.py` and `extension/package.json`.
2. Add the release to the package's CHANGELOG.md and replace `(unreleased)` in its heading with the date, e.g. `## 0.1.0 (2026-12-08)`. The tag check refuses a tag whose CHANGELOG section is missing or still unreleased.
3. Run `scripts/release-check.sh`: version consistency, publish flags and CHANGELOG sections, `cargo publish --workspace --dry-run`, `npm pack --dry-run` for both npm packages, the datashader-rs wheel and sdist (including a wheel built from the sdist and an import of the wheel), the datashader-bokeh sdist and wheel with `twine check`, and the list of files, Content-Types and keys the CDN upload would write (`dist/cdn`). CI runs the same script.
4. Commit, then tag and push each tag in the order above, waiting for each release workflow to finish before the next tag:

   ```
   git tag datashader-core-v0.1.0
   git push origin datashader-core-v0.1.0
   ```

All four release workflows (`release-crates.yml`, `release-npm.yml`, `release-datashader-rs.yml` and `release-datashader-bokeh.yml`) can also be started by hand (`workflow_dispatch`) to build, test and run publish dry runs without publishing.

### One-time setup

Publishing uses short-lived OIDC credentials, so the repository holds no registry tokens once this is done. In the GitHub repository settings, create one environment per package under Settings > Environments: `datashader-core`, `datashader-wasm`, `datashader-js`, `datashader-rs` and `datashader-bokeh`. Restricting each to tags matching `<package>-v*` and adding a required reviewer keeps a stray tag from publishing.

**PyPI** supports trusted publishers for projects that do not exist yet. On pypi.org, under Account > Publishing, add a pending publisher for each project:

| PyPI project | Owner | Repository | Workflow | Environment |
|---|---|---|---|---|
| datashader-rs | philippjfr | datashader-rs | `release-datashader-rs.yml` | `datashader-rs` |
| datashader-bokeh | philippjfr | datashader-rs | `release-datashader-bokeh.yml` | `datashader-bokeh` |

The first tagged release then creates the project.

**crates.io** can only add a trusted publisher to a crate that exists, so the first version of datashader-core is published by hand (0.1.0 is on crates.io):

1. Create an API token at crates.io > Account Settings > API Tokens (scope `publish-new`) and run `cargo login`.
2. From a clean checkout of the release commit: `cargo publish -p datashader-core`.
3. Under the crate's Settings > Trusted Publishing, add GitHub with owner `philippjfr`, repository `datashader-rs`, workflow `release-crates.yml` and the environment named after the crate.
4. Revoke the token. A tag for a version already on crates.io skips the publish step; from the next version on, the tags publish.

**npm** packages live in the `@holoviz` scope. npm can only add a trusted publisher to a package that exists, and it refuses tokens that bypass two-factor authentication for publishing. So the first version of each package is published by hand, from the tarball the `release-npm.yml` dry run (workflow_dispatch) uploads as its `npm` artifact: `npm publish holoviz-datashader-wasm-<version>.tgz --access public`, then the same for datashader-js. The tag for that version then finds it on npm, skips the publish and uploads to the CDN.

1. For each of `@holoviz/datashader-wasm` and `@holoviz/datashader-js`, under Settings > Trusted Publisher, add GitHub Actions with user `philippjfr`, repository `datashader-rs`, workflow `release-npm.yml` and the environment named after the unscoped package (`datashader-wasm` or `datashader-js`). Then, under Settings > Publishing access, require two-factor authentication and disallow tokens.
2. Later versions publish through OIDC with provenance; the repository needs no npm token.

The unscoped `datashader-wasm` and `datashader-js` 0.1.0 packages are deprecated in favour of the scoped names.

**cdn.holoviz.org** uses the HoloViz AWS credentials, the one exception to OIDC. Create an environment `cdn` with a required reviewer, restricted to tags matching `datashader-wasm-v*`, `datashader-js-v*` and `datashader-bokeh-v*`, and add the secrets `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` to it. The key needs `s3:ListBucket` and `s3:PutObject` on the `cdn.holoviz.org` bucket.
