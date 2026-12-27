"""Backend registry: built-in names, custom backends, 'auto' fallback and errors."""


def test_builtin_backends(ds_page):
    assert ds_page.evaluate("() => ds.backends()") == ["webgpu", "cpu"]
    err = ds_page.evaluate(
        "async () => { try { await ds.upload([0], [0], null, {backend: 'nope'}); } catch (e) { return e.message; } }"
    )
    assert err == "unknown backend 'nope'"


def test_custom_backend_is_selectable(ds_page):
    """A registered backend gets the offset float32 columns and serves Canvas.points."""
    res = ds_page.evaluate(
        """async () => {
          const seen = [];
          class EchoPoints extends ds.Points {
            constructor(x, y, values, ox, oy, cats, ncat) {
              super({backend: 'echo', n: x.length, ox, oy, hasValues: values !== null,
                     hasCats: cats !== null, ncat});
              this.x = x;
            }
            aggregate(width, height, xRange, yRange, agg) {
              seen.push({width, height, xRange, yRange, agg});
              return {data: new Uint32Array(width * height).fill(this.n), backend: 'echo'};
            }
          }
          let loads = 0;
          ds.registerBackend('echo', () => {
            loads++;
            return {upload: (...args) => new EchoPoints(...args)};
          });
          const pts = await ds.upload(new Float64Array([10, 11, 12]), new Float64Array([5, 6, 7]),
                                      null, {backend: 'echo'});
          const cv = new ds.Canvas({width: 4, height: 2, xRange: [10, 12], yRange: [5, 7]});
          const a = await cv.points(pts, null, {agg: 'count'});
          return {backend: pts.backend, isPoints: pts instanceof ds.Points, origin: [pts.ox, pts.oy],
                  x: Array.from(pts.x), data: Array.from(a.data), aggBackend: a.backend, seen, loads,
                  names: ds.backends()};
        }"""
    )
    assert res["backend"] == "echo" and res["isPoints"]
    assert res["origin"] == [10, 5]
    assert res["x"] == [0, 1, 2]
    assert res["data"] == [3] * 8 and res["aggBackend"] == "echo"
    assert res["seen"] == [{"width": 4, "height": 2, "xRange": [10, 12], "yRange": [5, 7], "agg": "count"}]
    assert res["loads"] == 1
    assert "echo" in res["names"]


def test_unavailable_backend(ds_page):
    """A loader returning null fails an explicit request and is skipped by 'auto'."""
    res = ds_page.evaluate(
        """async () => {
          const calls = [];
          ds.registerBackend('absent', ({explicit}) => { calls.push(explicit); return null; },
                             {auto: true});
          let err = null;
          try { await ds.upload([0], [0], null, {backend: 'absent'}); } catch (e) { err = e.message; }
          const hasGpu = (await ds.gpuInfo()) !== null;
          const auto = await ds.upload([0, 1], [0, 1], null, {backend: 'auto'});
          return {err, calls, auto: auto.backend, hasGpu};
        }"""
    )
    assert res["err"] == "backend 'absent' is not available"
    if res["hasGpu"]:
        assert res["auto"] == "webgpu" and res["calls"] == [True]
    else:
        assert res["auto"] == "cpu" and res["calls"] == [True, False]


def test_auto_backends_run_before_cpu(ds_page):
    res = ds_page.evaluate(
        """async () => {
          const order = [];
          ds.registerBackend('first', () => { order.push('first'); return null; }, {auto: true});
          ds.registerBackend('second', () => {
            order.push('second');
            return {upload: (x, y, v, ox, oy, c, n) => new ds.Points(
              {backend: 'second', n: x.length, ox, oy, hasValues: false, hasCats: false, ncat: 0})};
          }, {auto: true});
          const hasGpu = (await ds.gpuInfo()) !== null;
          const pts = await ds.upload([0, 1], [0, 1], null, {backend: 'auto'});
          return {order, backend: pts.backend, hasGpu};
        }"""
    )
    if res["hasGpu"]:
        assert res["backend"] == "webgpu" and res["order"] == []
    else:
        assert res["backend"] == "second" and res["order"] == ["first", "second"]
