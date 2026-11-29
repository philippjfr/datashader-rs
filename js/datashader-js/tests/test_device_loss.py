"""Device loss at the module level: readbacks racing a destroyed device.

Recovery of the Panel component is tested in examples/panel/tests/test_device_loss.py.
"""

import http.server
import threading

import pytest

from conftest import MODULE, _Handler


def test_mapasync_at_destroy_is_not_unhandled(browser_gpu, webgpu_available):
    """A readback issued as the device is destroyed raises DeviceLostError, never unhandled."""
    if not webgpu_available:
        pytest.skip("no WebGPU adapter")
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    page = browser_gpu.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)[-300:]))
    try:
        page.goto(f"{base}/blank.html")
        page.evaluate(f"async () => {{ window.ds = await import('{base}/{MODULE}'); }}")
        res = page.evaluate(
            """async () => {
              const unhandled = [];
              window.addEventListener('unhandledrejection', (e) => unhandled.push(String(e.reason)));
              const ctx = await ds.gpuContextForTests();
              const x = new Float32Array(2e5).map(() => Math.random());
              const pts = await ds.upload(x, x, null, {backend: 'webgpu'});
              const cv = new ds.Canvas({width: 64, height: 64, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
              const out = [];
              for (let k = 0; k < 5; k++) {
                const c = await ds.gpuContextForTests();
                const p = cv.points(pts, null, {agg: 'count'}).then(() => 'ok', (e) => e.name);
                if (k % 2) await new Promise((r) => setTimeout(r, k));
                c.device.destroy();
                out.push(await p);
                // a fresh upload on the new device for the next round
                Object.assign(pts, await ds.upload(x, x, null, {backend: 'webgpu'}));
              }
              await new Promise((r) => setTimeout(r, 300));
              return {out, unhandled};
            }"""
        )
        assert res["unhandled"] == [], res
        assert all(o in ("ok", "DeviceLostError") for o in res["out"]), res
        assert errors == []
    finally:
        page.close()
        srv.shutdown()
        srv.server_close()
