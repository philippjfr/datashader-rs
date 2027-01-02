// Points per polygon in WASM (single-threaded), in Node: `node tests/node/bench_zonal.mjs
// [maxPoints]`. A grid of 3,000 county-sized cells over a CONUS-sized box in degrees, every
// edge split into 180 pieces (about 720 vertices a cell), against points in lon/lat and in Web
// Mercator metres. Run scripts/check-mem.sh 8 first for more than 1e6 points.
import { ds, gauss, lcg, median } from './load.mjs';

const maxN = Number(process.argv[2] ?? 1e7);
if (maxN > 1e7) throw new Error('at most 1e7 points');
const sizes = [1e6, 1e7].filter((n) => n <= maxN);
const [X0, Y0, X1, Y1] = [-125, 24, -66, 50];
const [NX, NY, SPLIT] = [75, 40, 180];

function grid() {
  const coords = [];
  const rings = [0];
  const polygons = [0];
  const dx = (X1 - X0) / NX;
  const dy = (Y1 - Y0) / NY;
  for (let j = 0; j < NY; j++) {
    for (let i = 0; i < NX; i++) {
      const corners = [
        [X0 + i * dx, Y0 + j * dy],
        [X0 + (i + 1) * dx, Y0 + j * dy],
        [X0 + (i + 1) * dx, Y0 + (j + 1) * dy],
        [X0 + i * dx, Y0 + (j + 1) * dy],
      ];
      for (let k = 0; k < 4; k++) {
        const [ax, ay] = corners[k];
        const [bx, by] = corners[(k + 1) % 4];
        for (let s = 0; s < SPLIT; s++) coords.push(ax + ((bx - ax) * s) / SPLIT, ay + ((by - ay) * s) / SPLIT);
      }
      rings.push(coords.length / 2);
      polygons.push(rings.length - 1);
    }
  }
  return { coords: Float64Array.from(coords), rings: Int32Array.from(rings), polygons: Int32Array.from(polygons) };
}

function points(n, coordinates) {
  const rnd = lcg(7);
  const g = gauss(rnd);
  const cx = Array.from({ length: 200 }, () => X0 + 2 + rnd() * (X1 - X0 - 4));
  const cy = Array.from({ length: 200 }, () => Y0 + 2 + rnd() * (Y1 - Y0 - 4));
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (i % 2) {
      const k = Math.floor(rnd() * 200);
      x[i] = cx[k] + 0.4 * g();
      y[i] = cy[k] + 0.3 * g();
    } else {
      x[i] = X0 + rnd() * (X1 - X0);
      y[i] = Y0 + rnd() * (Y1 - Y0);
    }
  }
  const p = new ds.Points(n, 'float64', true, 5, coordinates);
  p.setX(x);
  p.setY(y);
  p.setValues(Float64Array.from({ length: n }, () => g()));
  p.setCategories(Int32Array.from({ length: n }, () => Math.floor(rnd() * 5)));
  return p;
}

const time = (fn) => median(5, fn);

const { coords, rings, polygons } = grid();
let t0 = performance.now();
const zones = new ds.Zones(coords, rings, polygons, undefined, 'lnglat');
const build = performance.now() - t0;
const [w, h] = zones.gridShape;
console.log(`${zones.length} zones, ${coords.length / 2 / zones.length} vertices each, raster ${w}x${h}, built in ${build.toFixed(0)} ms`);
for (const n of sizes) {
  for (const coordinates of ['cartesian', 'lnglat']) {
    t0 = performance.now();
    const p = points(n, coordinates);
    const count = time(() => p.zonal(zones, 'count'));
    const mean = time(() => p.zonal(zones, 'mean'));
    const cats = time(() => p.zonal(zones, 'count_cat'));
    const label = coordinates === 'cartesian' ? 'lon/lat points' : 'Web Mercator points';
    console.log(`n=${n.toExponential(0)} ${label}: count ${count.toFixed(1)} ms, mean ${mean.toFixed(1)} ms, count_cat ${cats.toFixed(1)} ms`);
    p.free();
  }
}
