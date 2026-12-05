// packPolygon on the CPU: select.wgsl's in_polygon replayed in float32 over the packed buffers
// must agree with the float64 even-odd rule away from the boundary. The Rust port has the same
// checks and pins the same small packing in crates/datashader-wgsl/tests/pack_polygon.rs.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { packPolygon, polygonEdges } from '../../src/gpu_select.js';

const f = Math.fround;
const split = (v) => {
  const hi = f(v);
  return [hi, f(v - hi)];
};

function contains(edges, x, y) {
  let inside = false;
  for (const [ax, ay, bx, by] of edges) {
    if (ay <= y && y < by && (bx - ax) * (y - ay) - (x - ax) * (by - ay) > 0) inside = !inside;
  }
  return inside;
}

function kernel(pk, p, r) {
  if (pk.nstrips === 0) return false;
  const diff = (p, r, q, ql) => f(f(p - q) + f(r - ql));
  const s = Math.min(Math.max(Math.floor(f(f(p[1] - pk.sy0) * pk.sscale)), 0), pk.nstrips - 1);
  let inside = false;
  for (let k = pk.strips[s]; k < pk.strips[s + 1]; k++) {
    const e = 8 * pk.strips[k];
    const ty = diff(p[1], r[1], pk.edges[e + 1], pk.edges[e + 5]);
    const tb = diff(p[1], r[1], pk.edges[e + 2], pk.edges[e + 6]);
    if (ty >= 0 && tb < 0) {
      const tx = diff(p[0], r[0], pk.edges[e], pk.edges[e + 4]);
      if (f(f(pk.edges[e + 3] * ty) - f(tx * pk.edges[e + 7])) > 0) inside = !inside;
    }
  }
  return inside;
}

function segDist([ax, ay, bx, by], x, y) {
  const [dx, dy] = [bx - ax, by - ay];
  const t = Math.min(Math.max(((x - ax) * dx + (y - ay) * dy) / Math.max(dx * dx + dy * dy, 1e-300), 0), 1);
  return Math.hypot(x - ax - t * dx, y - ay - t * dy);
}

function star(cx, cy, r, k, inner) {
  const out = [];
  for (let i = 0; i < 2 * k; i++) {
    const a = (Math.PI * i) / k;
    const rr = i % 2 === 0 ? r : inner * r;
    out.push(cx + rr * Math.cos(a), cy + rr * Math.sin(a));
  }
  return out;
}

function check(coords, ringOffsets, [ox, oy], x0, y0, w, tol) {
  const edges = polygonEdges(coords, ringOffsets);
  const pk = packPolygon(edges, ox, oy);
  let state = 12345;
  const rand = () => {
    state = (Math.imul(state, 1103515245) + 12345) >>> 0;
    return state / 2 ** 32;
  };
  let differ = 0;
  for (let i = 0; i < 100_000; i++) {
    const [x, y] = [x0 + rand() * w, y0 + rand() * w];
    const [px, rx] = split(x - ox);
    const [py, ry] = split(y - oy);
    const want = contains(edges, x, y);
    if (kernel(pk, [px, py], [rx, ry]) !== want) {
      const d = Math.min(...edges.map((e) => segDist(e, x, y)));
      assert.ok(d <= tol, `(${x}, ${y}) inside=${want} is ${d} from the boundary`);
      differ++;
    }
  }
  return { differ, nstrips: pk.nstrips };
}

test('many edges use every strip', () => {
  const { differ, nstrips } = check(star(0.45, 0.55, 0.5, 1500, 0.9), null, [0, 0], 0, 0, 1, 1e-6);
  assert.ok(nstrips > 100, `${nstrips}`);
  assert.equal(differ, 0);
});

test('holes, far from the origin and deep zoom', () => {
  for (const [x0, y0, w, origin] of [
    [0, 0, 1, [0, 0]],
    [1e6 + 0.123, -2.5e5 - 0.456, 1000, [1e6, -2.5e5]],
    [5e5, 5e5, 1e-3, [0, 0]],
    [-3, 7, 2, [-3, 7]],
  ]) {
    const [cx, cy] = [x0 + 0.45 * w, y0 + 0.55 * w];
    const outer = star(cx, cy, 0.45 * w, 40, 0.45);
    const hole = star(cx, cy, 0.15 * w, 25, 0.45);
    const tol = Math.max(Math.abs(x0), Math.abs(y0), w) * 2 ** -36;
    const { differ } = check([...outer, ...hole], [0, 80, 130], origin, x0, y0, w, tol);
    assert.ok(differ <= 2, `${differ} rows differ at ${x0}, ${y0}`);
  }
});

test('packing matches the Rust port', () => {
  const pk = packPolygon(polygonEdges([0, 0, 4, 1, 3, 4, 1, 3]), 0.5, 0.25);
  assert.deepEqual([pk.nedges, pk.nstrips, pk.sy0, pk.sscale], [4, 4, -0.25, 1]);
  assert.deepEqual(Array.from(pk.strips), [5, 8, 11, 14, 17, 0, 1, 3, 0, 1, 3, 1, 2, 3, 1, 2, 3]);
  assert.deepEqual(Array.from(pk.edges.subarray(0, 8)), [-0.5, -0.25, 0.75, 4, 0, 0, 0, 1]);
});
