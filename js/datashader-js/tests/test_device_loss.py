"""Device loss at the module level: readbacks racing a destroyed device.

Recovery of the Panel component is tested in examples/panel/tests/test_device_loss.py.
"""

import http.server
import io
import threading

import numpy as np
from PIL import Image

from conftest import MODULE, _Handler


def test_mapasync_at_destroy_is_not_unhandled(browser_gpu, require_webgpu):
    """A readback issued as the device is destroyed raises DeviceLostError, never unhandled."""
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


def test_canvas_reconfigured_after_device_loss(ds_page, require_webgpu):
    """A canvas shaded before a device loss renders on the new device like a fresh canvas.

    A presented WebGPU canvas cannot be read back reliably once the frame's task has yielded,
    so the pictures are compared in screenshots of the canvas elements. A canvas left
    configured for the lost device keeps showing its last frame.
    """
    ds_page.evaluate(
        """async () => {
          const n = 50000, x = new Float64Array(n), y = new Float64Array(n);
          for (let i = 0; i < n; i++) { x[i] = Math.sin(i) * 0.5 + 0.5; y[i] = Math.cos(i * 1.3) * 0.5 + 0.5; }
          const fresh = document.createElement('canvas');
          fresh.id = 'fresh';
          document.body.appendChild(fresh);
          window.frame = async (id, cmap) => {
            const pts = await ds.upload(x, y, null, {backend: 'webgpu'});
            const cv = new ds.Canvas({width: 64, height: 48, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
            const a = await cv.points(pts, null, {agg: 'count', keepOnGpu: true});
            const canvas = document.getElementById(id);
            await ds.shadeToCanvas(a, canvas, {how: 'eq_hist', cmap, background: '#000000'});
            a.destroy();
            pts.destroy();
            return await ds.gpuStats();
          };
        }"""
    )

    def shot(selector):
        png = ds_page.locator(selector).screenshot()
        return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))

    gen0 = ds_page.evaluate("() => frame('c', 'fire')")["generation"]
    fire = shot("#c")
    assert ds_page.evaluate("() => ds.forceDeviceLoss()")
    stats = ds_page.evaluate("() => frame('c', 'viridis')")
    ds_page.evaluate("() => frame('fresh', 'viridis')")
    reused, fresh = shot("#c"), shot("#fresh")
    assert stats["generation"] > gen0
    assert stats["uncaptured"] == 0, stats
    assert fresh.shape[:2] == (48, 64)
    assert (fresh.sum(axis=2) > 0).sum() > 100
    assert not np.array_equal(fresh, fire)
    assert np.array_equal(reused, fresh)
    assert ds_page.errors == []
