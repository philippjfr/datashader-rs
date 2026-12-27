"""Traces the server-frame benchmark app (main.py) for a set of configurations.

From the repository root, with the Bokeh extension built and datashader_rs installed into the
environment (``pixi run build``), under the exclusive browser lock:

    scripts/browser-lock.sh --exclusive scripts/to.sh 3600 pixi run --frozen \\
        python benchmarks/server_frames/run.py --data atlas --atlas DIR --out OUTDIR \\
        "counts:sums=none" "sums:sums=8" "counts-cpu:sums=none&backend=cpu"

Each configuration is ``label:query``, the query arguments of main.py. One server serves every
configuration of a dataset; each trace (examples/bokeh/census_hybrid/trace.py, dpr 2) writes
``OUTDIR/<data>_<label>.json`` and the summaries are printed as one JSON line each. The atlas
zooms into its centre with 6 zoom gestures and 2 pans, census into Manhattan with 12 and 4.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TRACE = REPO / "examples" / "bokeh" / "census_hybrid" / "trace.py"
sys.path.insert(0, str(REPO / "tests"))
from browser_utils import free_port


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+", help="label:query")
    ap.add_argument("--data", choices=["census", "atlas"], default="census")
    ap.add_argument("--n", default="1e7", help="census points")
    ap.add_argument("--atlas", help="directory with the atlas's x_f32.npy, y_f32.npy and cat_u8.npy")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    port = free_port()
    env = dict(os.environ, BENCH_DATASET=a.data, BENCH_N=a.n, **({"BENCH_ATLAS": a.atlas} if a.atlas else {}))
    server = subprocess.Popen(
        [sys.executable, "-m", "bokeh", "serve", str(Path(__file__).parent), "--port", str(port),
         "--address", "127.0.0.1", "--allow-websocket-origin", f"127.0.0.1:{port}",
         "--websocket-max-message-size", str(2**30)],
        env=env,
        stdout=(a.out / f"server_{a.data}.log").open("w"),
        stderr=subprocess.STDOUT,
    )  # fmt: skip
    url = f"http://127.0.0.1:{port}/server_frames"
    try:
        for _ in range(300):
            if server.poll() is not None:
                raise SystemExit(f"server exited with {server.returncode}; see {a.out / f'server_{a.data}.log'}")
            try:
                urllib.request.urlopen(url, timeout=60)
                break
            except OSError:
                time.sleep(1)
        else:
            raise SystemExit(f"server did not respond at {url}; see {a.out / f'server_{a.data}.log'}")
        extra = ["--target", "5.2,0.5", "--zoom-gestures", "6", "--pans", "2"] if a.data == "atlas" else []
        for config in a.configs:
            label, _, query = config.partition(":")
            out = a.out / f"{a.data}_{label}.json"
            size = ["--dpr", "2", "--width", "1600", "--height", "1000"]
            cmd = [sys.executable, str(TRACE), f"{url}?{query}", *size, *extra, "--out", str(out)]
            log = (a.out / f"{a.data}_{label}.log").open("w")
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=900, check=False)
            summary = json.loads(out.read_text())["summary"] if out.exists() else None
            print(
                json.dumps({"data": a.data, "label": label, "query": query, "summary": summary}),
                flush=True,
            )
    finally:
        server.terminate()
        server.wait()


if __name__ == "__main__":
    main()
