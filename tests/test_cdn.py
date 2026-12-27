"""scripts/cdn.py: staging from npm tarballs and wheels, the checks, and the upload against a fake aws CLI."""

import io
import json
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
from packaging.version import Version

ROOT = Path(__file__).resolve().parent.parent
CDN = ROOT / "scripts" / "cdn.py"

JS_FILES = {
    "package/package.json": json.dumps({"name": "@holoviz/datashader-js", "version": "1.2.3"}),
    "package/README.md": "# datashader-js\n",
    "package/LICENSE": "BSD\n",
    "package/dist/datashader.mjs": "export const a = 1;\n",
    "package/dist/datashader.min.mjs": "export const a=1;\n//# sourceMappingURL=datashader.min.mjs.map\n",
    "package/dist/datashader.min.mjs.map": "{}",
    "package/dist/datashader.d.mts": "export * from '../src/datashader.js';\n",
    "package/dist/datashader-wasm.mjs": "export const b = 1;\n",
    "package/dist/datashader-wasm.min.mjs": "export const b=1;\n",
    "package/dist/datashader-deckgl.mjs": "export const c = 1;\n",
    "package/dist/datashader-deckgl.min.mjs": "export const c=1;\n",
    "package/dist/datashader-deckgl-wasm.mjs": "export const d = 1;\n",
    "package/dist/datashader-deckgl-wasm.min.mjs": "export const d=1;\n",
    "package/src/datashader.d.ts": "export declare const a: number;\n",
}


def cdn(*args, path=None, check=True):
    env = dict(os.environ)
    if path is not None:
        env["PATH"] = f"{path}{os.pathsep}{env['PATH']}"
    res = subprocess.run([sys.executable, str(CDN), *map(str, args)], capture_output=True, text=True, env=env)
    if check and res.returncode != 0:
        raise AssertionError(res.stderr)
    return res


def npm_tarball(path, files):
    with tarfile.open(path, "w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def wheel(path, version="1.2.3"):
    # Match Hatchling's PEP 440 normalization of wheel metadata and dist-info directory names.
    normalized = str(Version(version))
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            f"datashader_bokeh-{normalized}.dist-info/METADATA",
            f"Metadata-Version: 2.4\nName: datashader-bokeh\nVersion: {normalized}\n",
        )
        zf.writestr("datashader_bokeh/__init__.py", "")
        zf.writestr("datashader_bokeh/dist/datashader_bokeh.js", "Bokeh.register_plugin();\n")
        zf.writestr("datashader_bokeh/dist/datashader_bokeh.min.js", "Bokeh.register_plugin();\n")
        zf.writestr("datashader_bokeh/dist/build-info.json", '{"bokeh": "3.10.2"}')
    return path


@pytest.fixture
def staged(tmp_path):
    out = tmp_path / "cdn"
    cdn("stage", "datashader-js", npm_tarball(tmp_path / "js.tgz", JS_FILES), "--out", out)
    cdn("stage", "datashader-bokeh", wheel(tmp_path / "datashader_bokeh-1.2.3-py3-none-any.whl"), "--out", out)
    return out


@pytest.fixture
def fake_aws(tmp_path):
    """An `aws` that logs its arguments; `aws s3 ls` answers as FAKE_LS says (empty, exists or error)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "aws.log"
    script = bin_dir / "aws"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"open({str(log)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1:3] == ['s3', 'ls']:\n"
        "    mode = os.environ.get('FAKE_LS', 'empty')\n"
        "    if mode == 'exists': print('2026-12-09 10:00:00 1 dist/datashader.mjs'); sys.exit(0)\n"
        "    if mode == 'error': print('An error occurred (AccessDenied)', file=sys.stderr); sys.exit(254)\n"
        "    sys.exit(1)\n"
    )
    script.chmod(0o755)

    def calls():
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    return bin_dir, calls


def test_stage_mirrors_the_npm_package_and_the_wheel_dist(staged):
    js = sorted(
        p.relative_to(staged / "datashader-js" / "1.2.3").as_posix()
        for p in staged.rglob("*")
        if p.is_file() and "datashader-js" in p.parts
    )
    assert js == sorted(name.removeprefix("package/") for name in JS_FILES)
    bokeh = staged / "datashader-bokeh" / "1.2.3"
    assert sorted(p.name for p in (bokeh / "dist").iterdir()) == [
        "build-info.json",
        "datashader_bokeh.js",
        "datashader_bokeh.min.js",
    ]
    assert not (bokeh / "__init__.py").exists()


def test_stage_refuses_another_package_and_unsafe_members(tmp_path):
    res = cdn(
        "stage", "datashader-wasm", npm_tarball(tmp_path / "js.tgz", JS_FILES), "--out", tmp_path / "out", check=False
    )
    assert res.returncode != 0 and "not @holoviz/datashader-wasm" in res.stderr
    evil = npm_tarball(tmp_path / "evil.tgz", {**JS_FILES, "package/../../escaped.js": "x"})
    res = cdn("stage", "datashader-js", evil, "--out", tmp_path / "out", check=False)
    assert res.returncode != 0 and "refusing archive member" in res.stderr
    assert not (tmp_path / "escaped.js").exists()


def test_dry_run_lists_keys_and_content_types(staged, fake_aws):
    bin_dir, calls = fake_aws
    out = cdn("upload", staged, "--dry-run", path=bin_dir).stdout
    assert (
        "application/javascript; charset=utf-8    s3://cdn.holoviz.org/datashader-js/1.2.3/dist/datashader.min.mjs"
        in out
    )
    assert (
        "application/json; charset=utf-8          s3://cdn.holoviz.org/datashader-js/1.2.3/dist/datashader.min.mjs.map"
        in out
    )
    assert (
        "text/plain; charset=utf-8                s3://cdn.holoviz.org/datashader-js/1.2.3/src/datashader.d.ts" in out
    )
    assert "s3://cdn.holoviz.org/datashader-bokeh/1.2.3/dist/datashader_bokeh.min.js" in out
    assert calls() == []


@pytest.mark.parametrize(
    "change, error",
    [
        (lambda v: (v / "dist" / "datashader.mjs").unlink(), "missing dist/datashader.mjs"),
        (lambda v: (v / "dist" / "notes.txt").write_text("x"), "no Content-Type"),
        (lambda v: (v / "dist" / "datashader.min.mjs.map").write_text("{"), "invalid JSON"),
        (lambda v: (v / "dist" / "datashader.mjs").write_bytes(b"\xff\xfe"), "not UTF-8"),
        (lambda v: (v / "dist" / "module.wasm").write_bytes(b"MZ"), "not a WebAssembly module"),
    ],
)
def test_upload_refuses_a_bad_tree(staged, fake_aws, change, error):
    bin_dir, calls = fake_aws
    change(staged / "datashader-js" / "1.2.3")
    res = cdn("upload", staged, path=bin_dir, check=False)
    assert res.returncode != 0 and error in res.stderr
    assert calls() == []


def test_tag_must_name_exactly_the_staged_release(staged, fake_aws):
    bin_dir, calls = fake_aws
    res = cdn("upload", staged, "--tag", "datashader-js-v1.2.3", "--dry-run", path=bin_dir, check=False)
    assert res.returncode != 0 and "staged: datashader-bokeh/1.2.3/, datashader-js/1.2.3/" in res.stderr
    (staged / "datashader-bokeh").rename(staged.parent / "bokeh-elsewhere")
    res = cdn("upload", staged, "--tag", "datashader-js-v1.2.4", "--dry-run", path=bin_dir, check=False)
    assert res.returncode != 0 and "releases datashader-js/1.2.4/" in res.stderr
    cdn("upload", staged, "--tag", "datashader-js-v1.2.3", "--dry-run", path=bin_dir)
    assert calls() == []


def test_upload_sets_content_type_and_cache_control(staged, fake_aws):
    bin_dir, calls = fake_aws
    cdn("upload", staged, path=bin_dir)
    ls = [c for c in calls() if c[:2] == ["s3", "ls"]]
    assert ls == [
        ["s3", "ls", "s3://cdn.holoviz.org/datashader-bokeh/1.2.3/"],
        ["s3", "ls", "s3://cdn.holoviz.org/datashader-js/1.2.3/"],
    ]
    cps = {c[3]: c for c in calls() if c[:2] == ["s3", "cp"]}
    assert len(cps) == len(JS_FILES) + 3
    cp = cps["s3://cdn.holoviz.org/datashader-js/1.2.3/dist/datashader.min.mjs"]
    assert cp[cp.index("--content-type") + 1] == "application/javascript; charset=utf-8"
    assert cp[cp.index("--cache-control") + 1] == "public, max-age=31536000, immutable"


@pytest.mark.parametrize("mode, error", [("exists", "refusing to overwrite"), ("error", "AccessDenied")])
def test_upload_never_overwrites_a_published_version(staged, fake_aws, monkeypatch, mode, error):
    bin_dir, calls = fake_aws
    monkeypatch.setenv("FAKE_LS", mode)
    res = cdn("upload", staged, path=bin_dir, check=False)
    assert res.returncode != 0 and error in res.stderr
    assert not [c for c in calls() if c[:2] == ["s3", "cp"]]


def _load_check_versions():
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_versions", ROOT / "scripts" / "check_versions.py")
    cv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cv)
    return cv


@pytest.mark.parametrize("version", ["0.3.0rc1", "0.3.0a1", "0.3.0b2", "0.3.0.dev1"])
def test_check_versions_and_cdn_accept_bokeh_prerelease_tags(tmp_path, fake_aws, version):
    cv = _load_check_versions()
    tag = f"datashader-bokeh-v{version}"
    assert cv.parse_tag(tag) == ("datashader-bokeh", version)

    # Also verify the CLI accepts the tag format (it fails only on the repo's current version).
    cli = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_versions.py"), "--tag", tag],
        capture_output=True,
        text=True,
    )
    assert "is not <package>-v<version>" not in cli.stdout
    assert f"tag {tag} -> pypi datashader-bokeh" in cli.stdout

    out = tmp_path / "cdn"
    cdn(
        "stage",
        "datashader-bokeh",
        wheel(tmp_path / f"datashader_bokeh-{version}-py3-none-any.whl", version),
        "--out",
        out,
    )
    bin_dir, _ = fake_aws
    cdn("upload", out, "--dry-run", "--tag", tag, path=bin_dir)


def test_bokeh_normalized_wheel_rejects_hyphenated_prerelease_tag(tmp_path, fake_aws):
    # Hatchling normalizes 0.3.0-rc.1 to 0.3.0rc1 in METADATA, so only the canonical tag matches.
    out = tmp_path / "cdn"
    cdn(
        "stage",
        "datashader-bokeh",
        wheel(tmp_path / "datashader_bokeh-0.3.0rc1-py3-none-any.whl", "0.3.0-rc.1"),
        "--out",
        out,
    )
    bin_dir, _ = fake_aws
    res = cdn("upload", out, "--dry-run", "--tag", "datashader-bokeh-v0.3.0-rc.1", path=bin_dir, check=False)
    assert res.returncode != 0
    assert "releases datashader-bokeh/0.3.0-rc.1/, staged: datashader-bokeh/0.3.0rc1/" in res.stderr
    cdn("upload", out, "--dry-run", "--tag", "datashader-bokeh-v0.3.0rc1", path=bin_dir)


@pytest.mark.parametrize("package", ["datashader-core", "datashader-wasm", "datashader-js", "datashader-rs"])
def test_check_versions_accepts_semver_prerelease_tags(package):
    cv = _load_check_versions()
    assert cv.parse_tag(f"{package}-v0.3.0-rc.1") == (package, "0.3.0-rc.1")


def test_cdn_accepts_npm_semver_prerelease_tag(tmp_path, fake_aws):
    version = "0.3.0-rc.1"
    files = {
        **JS_FILES,
        "package/package.json": json.dumps({"name": "@holoviz/datashader-js", "version": version}),
    }
    out = tmp_path / "cdn"
    cdn("stage", "datashader-js", npm_tarball(tmp_path / "js.tgz", files), "--out", out)
    bin_dir, _ = fake_aws
    cdn("upload", out, "--dry-run", "--tag", f"datashader-js-v{version}", path=bin_dir)
