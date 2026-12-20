"""Stage, check and upload the browser files published to cdn.holoviz.org.

    python scripts/cdn.py stage datashader-js dist/npm/datashader-js-0.1.0.tgz --out dist/cdn
    python scripts/cdn.py stage datashader-bokeh dist/datashader-bokeh/datashader_bokeh-0.1.0-py3-none-any.whl \
        --out dist/cdn
    python scripts/cdn.py upload dist/cdn --dry-run
    python scripts/cdn.py upload dist/cdn --tag datashader-js-v0.1.0      # needs AWS credentials

`stage` copies the files of a built package, without rebuilding anything, into
<out>/<package>/<version>/, the layout of the bucket: the npm packages (datashader-wasm,
datashader-js) from the tarball `npm pack` writes, so a path under <version>/ is the same as in
the npm package, and datashader-bokeh's BokehJS extension from the wheel, under dist/ as in the
Python package.

`upload` lists every file with its size, Content-Type and target key, and fails on a file type
it has no Content-Type for, on a package missing its entry points or on a malformed .json or
.wasm. Without --dry-run it then refuses to upload a <package>/<version>/ prefix that already
has objects, and copies each file with its Content-Type and an immutable Cache-Control. With
--tag it also checks that the staged tree is exactly that release. Uses the AWS CLI.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

BUCKET = "cdn.holoviz.org"
CACHE_CONTROL = "public, max-age=31536000, immutable"

PACKAGES = ("datashader-wasm", "datashader-js", "datashader-bokeh")

# Without these S3 guesses from the extension: .ts as video/mp2t, .mjs and .map not at all.
CONTENT_TYPES = {
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".wasm": "application/wasm",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    # TypeScript declarations (.d.ts, .d.mts) are read by editors, never executed.
    ".ts": "text/plain; charset=utf-8",
    ".mts": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
}
NAMED_TYPES = {"LICENSE": "text/plain; charset=utf-8"}

# Files a release of each package must have, relative to <version>/.
REQUIRED = {
    "datashader-wasm": [
        "package.json",
        "pkg/datashader_wasm.js",
        "pkg/datashader_wasm_inline.js",
        "pkg/datashader_wasm_bg.wasm",
    ],
    "datashader-js": [
        "package.json",
        "dist/datashader.mjs",
        "dist/datashader.min.mjs",
        "dist/datashader-wasm.mjs",
        "dist/datashader-wasm.min.mjs",
        "dist/datashader-deckgl.mjs",
        "dist/datashader-deckgl.min.mjs",
        "dist/datashader-deckgl-wasm.mjs",
        "dist/datashader-deckgl-wasm.min.mjs",
    ],
    "datashader-bokeh": ["dist/datashader_bokeh.js", "dist/datashader_bokeh.min.js", "dist/build-info.json"],
}

VERSION = re.compile(r"\d+\.\d+\.\d+(?:[-.]?[0-9A-Za-z.]+)?")


def fail(msg):
    sys.exit(f"cdn: {msg}")


def safe_relpath(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        fail(f"refusing archive member {name!r}")
    return path


def stage_npm(package, tarball, out):
    with tarfile.open(tarball) as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        manifest = json.load(tar.extractfile("package/package.json"))
        if manifest["name"] != f"@holoviz/{package}":
            fail(f"{tarball} is {manifest['name']}, not @holoviz/{package}")
        dest = out / package / manifest["version"]
        for m in members:
            rel = safe_relpath(m.name)
            if rel.parts[0] != "package":
                fail(f"unexpected member {m.name!r} in {tarball}")
            target = dest.joinpath(*rel.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    return dest


def stage_wheel(package, wheel, out):
    with zipfile.ZipFile(wheel) as zf:
        metadata = next(n for n in zf.namelist() if n.endswith(".dist-info/METADATA"))
        fields = dict(line.split(": ", 1) for line in zf.read(metadata).decode().splitlines() if ": " in line)
        if fields["Name"] != package:
            fail(f"{wheel} is {fields['Name']}, not {package}")
        dest = out / package / fields["Version"]
        prefix = package.replace("-", "_") + "/dist/"
        for name in zf.namelist():
            if not name.startswith(prefix) or name.endswith("/"):
                continue
            rel = safe_relpath(name[len(prefix) :])
            target = dest / "dist" / Path(*rel.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(name))
    return dest


def stage(args):
    if args.package not in PACKAGES:
        fail(f"unknown package {args.package!r}; one of {', '.join(PACKAGES)}")
    src = Path(args.archive)
    if src.suffix == ".tgz":
        dest = stage_npm(args.package, src, Path(args.out))
    elif src.suffix == ".whl":
        dest = stage_wheel(args.package, src, Path(args.out))
    else:
        fail(f"expected an npm .tgz or a .whl, got {src}")
    print(f"staged {args.package} from {src} in {dest}")


def content_type(path):
    if path.name in NAMED_TYPES:
        return NAMED_TYPES[path.name]
    return CONTENT_TYPES.get(path.suffix)


def check_file(path):
    data = path.read_bytes()
    if path.suffix in (".json", ".map"):
        try:
            json.loads(data)
        except ValueError as e:
            return f"invalid JSON: {e}"
    elif path.suffix == ".wasm":
        if not data.startswith(b"\0asm"):
            return "not a WebAssembly module"
    else:
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as e:
            return f"not UTF-8: {e}"
    return None


def plan(root, tag):
    """The files under root as (path, key, content type), after checking all of them."""
    errors = []
    uploads = []
    prefixes = []
    for pkg_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if pkg_dir.name not in PACKAGES:
            errors.append(f"{pkg_dir}: not a package published to the CDN")
            continue
        for version_dir in sorted(p for p in pkg_dir.iterdir() if p.is_dir()):
            version = version_dir.name
            if not VERSION.fullmatch(version):
                errors.append(f"{version_dir}: not a version")
                continue
            prefixes.append(f"{pkg_dir.name}/{version}/")
            files = sorted(p for p in version_dir.rglob("*") if p.is_file())
            rels = {p.relative_to(version_dir).as_posix() for p in files}
            errors += [f"{version_dir}: missing {r}" for r in REQUIRED[pkg_dir.name] if r not in rels]
            for path in files:
                ctype = content_type(path)
                if ctype is None:
                    errors.append(f"{path}: no Content-Type for this file type")
                    continue
                if problem := check_file(path):
                    errors.append(f"{path}: {problem}")
                uploads.append((path, f"{pkg_dir.name}/{version}/{path.relative_to(version_dir).as_posix()}", ctype))
        stray = [p for p in pkg_dir.iterdir() if not p.is_dir()]
        errors += [f"{p}: outside a <version>/ directory" for p in stray]
    if not prefixes:
        errors.append(f"{root}: nothing staged")
    if tag is not None:
        package, _, version = tag.rpartition("-v")
        if prefixes != [f"{package}/{version}/"]:
            errors.append(f"tag {tag} releases {package}/{version}/, staged: {', '.join(prefixes) or 'nothing'}")
    if errors:
        fail("\n".join(["the staged tree is not uploadable:", *errors]))
    return prefixes, uploads


def run(cmd, dry_run):
    print("+", " ".join(f"'{c}'" if " " in c else c for c in cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True)


def prefix_exists(prefix):
    """Whether s3://BUCKET/prefix has objects. `aws s3 ls` exits 1 without output when it has none."""
    res = subprocess.run(["aws", "s3", "ls", f"s3://{BUCKET}/{prefix}"], capture_output=True, text=True)
    if res.returncode == 0 and res.stdout.strip():
        return True
    if res.returncode == 1 and not res.stdout.strip() and not res.stderr.strip():
        return False
    fail(f"aws s3 ls s3://{BUCKET}/{prefix} failed ({res.returncode}): {res.stderr.strip() or res.stdout.strip()}")


def upload(args):
    root = Path(args.root)
    prefixes, uploads = plan(root, args.tag)
    width = max(len(str(p.relative_to(root))) for p, _, _ in uploads)
    for path, key, ctype in uploads:
        print(f"{path.stat().st_size:>10,}  {str(path.relative_to(root)):<{width}}  {ctype:<40} s3://{BUCKET}/{key}")
    total = sum(p.stat().st_size for p, _, _ in uploads)
    print(f"{len(uploads)} files, {total:,} bytes, Cache-Control: {CACHE_CONTROL}")
    for prefix in prefixes:
        print(f"https://{BUCKET}/{prefix}")
    if args.dry_run:
        print("dry run: would refuse any prefix that already has objects, then run:")
    else:
        existing = [p for p in prefixes if prefix_exists(p)]
        if existing:
            fail(f"refusing to overwrite s3://{BUCKET}/{', '.join(existing)}: a published version is immutable")
    for path, key, ctype in uploads:
        cmd = ["aws", "s3", "cp", str(path), f"s3://{BUCKET}/{key}", "--content-type", ctype]
        run([*cmd, "--cache-control", CACHE_CONTROL, "--only-show-errors"], args.dry_run)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stage", help="copy a built package's browser files into the upload tree")
    p.add_argument("package", choices=PACKAGES)
    p.add_argument("archive", help="the npm tarball (.tgz) or wheel (.whl)")
    p.add_argument("--out", required=True)
    p.set_defaults(func=stage)
    p = sub.add_parser("upload", help="list, check and upload the staged tree")
    p.add_argument("root")
    p.add_argument("--tag", help="the release tag; the tree must hold exactly that package and version")
    p.add_argument("--dry-run", action="store_true", help="list and check only; print the aws commands")
    p.set_defaults(func=upload)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
