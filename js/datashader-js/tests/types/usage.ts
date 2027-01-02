// Compile-only check that the generated declarations describe the public API usefully.
import {
  Aggregate,
  CAPABILITIES_VERSION,
  Canvas,
  CMAPS,
  DeviceLostError,
  Points,
  Selection,
  aggregateFromWire,
  decodeAggregate,
  downsample,
  dynspreadAggregate,
  gpuInfo,
  measureBandwidth,
  normalize,
  onDeviceLost,
  percentileSpan,
  registerBackend,
  select,
  shade,
  shadeToCanvas,
  capabilities,
  upload,
  uploadArrow,
  readArrow,
  ArrowTable,
  asArrowTable,
  crsCoordinates,
  decodeWkb,
  type Backend,
  type Geometry,
  type BandwidthEstimate,
  type Capabilities,
  type DownsampleAlgorithm,
  type DownsampleOptions,
  type ShadeOptions,
} from '@holoviz/datashader-js';
import * as bundle from '@holoviz/datashader-js/bundle';
import * as bundleWasm from '@holoviz/datashader-js/bundle-wasm';
import { WasmPoints, registerWasmBackend } from '@holoviz/datashader-js/wasm';
import * as wasmInline from '@holoviz/datashader-js/wasm-inline';
import { WorkerPoints, registerWorkerBackend, terminateWorkers, workerInfo, type WorkerInfo } from '@holoviz/datashader-js/worker';

export async function usage(canvas: HTMLCanvasElement): Promise<void> {
  const x = new Float64Array([0, 1]);
  const y = new Float64Array([0, 1]);
  const cvs = new Canvas({ width: 10, height: 10, xRange: [0, 1], yRange: [0, 1] });
  const agg: Aggregate = await cvs.points(x, y, { agg: 'mean', values: x });
  const data: Uint32Array | Float32Array = await agg.read();
  const cell: { col: number; row: number } | null = agg.cellAt(0.5, 0.5);
  const value: number | Uint32Array = await agg.readCell(cell?.col ?? 0, cell?.row ?? 0);
  const rect: { col: number; row: number; width: number; height: number; data: Uint32Array | Float32Array } = await agg.readRect(-2, -2, 5, 5);
  const opts: ShadeOptions = { cmap: 'fire', how: 'log', spread: { mode: 'dynspread', maxPx: 2 } };
  const img: ImageData = shade(agg, opts);
  const pts: Points = await upload(x, y, null, { backend: 'webgpu', categories: new Uint8Array(2), ncat: 1, origin: [0, 0] });
  const gpuAgg = await cvs.points(pts, null, { agg: 'count_cat', keepOnGpu: true });
  const table: ArrowTable = readArrow(new ArrayBuffer(0));
  const codes: Int32Array = table.codes('cat');
  const names: string[] | null = table.categories('cat');
  const arrowPts: Points = await uploadArrow(table, { x: 'x', y: 'y', categories: 'cat', backend: 'webgpu' });
  const catNames: string[] | null = arrowPts.categoryNames;
  const geoCols: string[] = table.geometryColumns();
  const ext: string | undefined = table.metadata('geometry')['ARROW:extension:name'];
  const geom: Geometry = table.geometry(geoCols[0], { coordinates: 'mercator' });
  const offsets: Int32Array[] = geom.offsets;
  const wkb = decodeWkb([new Uint8Array(21), null]);
  const geoCoords: 'lnglat' | 'mercator' | 'cartesian' = crsCoordinates('EPSG:4326', 'geoarrow') ?? geom.coordinates;
  const jsTable = asArrowTable({ schema: { fields: [] }, getChild: () => null });
  const geoPts: Points = await uploadArrow(jsTable, { geometry: 'geometry', backend: 'cpu' });
  void [ext, offsets, wkb.valid, geoCoords, geoPts];
  const box: Selection = Selection.fromIndices(2, [1]);
  const split: Aggregate = await cvs.points(pts, null, { selection: box, selectionMode: 'split', keepOnGpu: true });
  const { shade_ms } = await shadeToCanvas(gpuAgg, canvas, { colorKey: ['#ff0000'], background: '#000000' });
  const { lo, hi } = normalize(agg as { data: Float32Array }, 'eq_hist');
  const robust: [number, number] | null = percentileSpan(agg as { data: Float32Array }, [1, 99]);
  shade(agg, { how: 'linear', percentiles: [2, 98] });
  void robust;
  const spread: { data: Float32Array; px: number } = dynspreadAggregate(new Float32Array(4), 2, 2);
  const info = await gpuInfo();
  const caps: Capabilities = await capabilities({ bandwidthUrl: '/probe.bin', bandwidthTimeoutMs: 2000 });
  const maxBind: number | undefined = caps.webgpu?.limits.max_storage_buffer_binding_size;
  const simd: boolean = caps.wasm.simd && caps.version === CAPABILITIES_VERSION;
  const bw: BandwidthEstimate | null = await measureBandwidth('/probe.bin');
  const unsubscribe: () => boolean = onDeviceLost(({ reason }) => console.log(reason));
  const backend: Backend = { upload: (xs, ys, values, ox, oy) => new Points({ backend: 'mine', n: xs.length, ox, oy, hasValues: values !== null, hasCats: false, ncat: 0 }) };
  registerBackend('mine', () => backend, { auto: false });
  const fire: [number, number, number][] = CMAPS.fire;
  const err = new DeviceLostError('unknown', 'reset');
  await new bundle.Canvas({ backend: 'cpu' }).points(x, y);
  registerWasmBackend({ module: () => import('@holoviz/datashader-wasm/inline'), auto: true });
  const wpts = await upload(x, y, null, { backend: 'wasm' });
  const isWasm: boolean = wpts instanceof WasmPoints;
  wasmInline.registerWasmBackend({ auto: false });
  const sameClass: boolean = wasmInline.WasmPoints === WasmPoints;
  const fallback: string = await bundleWasm.fallbackBackend();
  registerWorkerBackend({ workers: 2, module: '/datashader_wasm.js', wasm: '/datashader_wasm_bg.wasm', auto: false });
  const tpts = await upload(x, y, null, { backend: 'worker' });
  const tinfo: WorkerInfo | null = tpts instanceof WorkerPoints ? tpts.info : await workerInfo();
  const capability: string | undefined = tinfo?.capability;
  await terminateWorkers();
  void [data, value, img, split, shade_ms, lo, hi, spread, info, unsubscribe, fire, err, isWasm, sameClass, fallback, capability];

  // @ts-expect-error unknown reduction
  await cvs.points(x, y, { agg: 'median' });
  // @ts-expect-error unknown selection mode
  await cvs.points(x, y, { selection: Selection.full(2), selectionMode: 'both' });
  // @ts-expect-error unknown normalization
  shade(agg, { how: 'sqrt' });

  const wire = await decodeAggregate(new ArrayBuffer(96));
  const id: bigint = wire.id;
  const codec: 'none' | 'deflate' | 'zstd' = wire.codec;
  const values: Uint32Array | Float32Array | Float64Array = wire.data;
  const served = await aggregateFromWire(new Uint8Array(96));
  const span: [number, number] = served.wire.span;
  shade(served);
  void id, codec, values, span;
}

export function selections(expr: Float32Array): Uint8Array {
  const high: Selection = select(expr, 'gt', [1.5]);
  const n: number = high.and(Selection.full(expr.length)).invert().count();
  const words: Uint32Array = high.words;
  for (const row of high) console.log(row + n + words.length);
  // @ts-expect-error unknown predicate
  select(expr, 'eq', [1]);
  return Selection.decode(high.encode(), high.length).encode();
}

export async function queries(pts: Points, lasso: Float64Array, earlier: Selection): Promise<number> {
  const high: Selection = await pts.selectWhere('values', 'gt', [2]);
  const sel: Selection = await pts.query({
    and: [{ polygon: lasso }, { where: 'categories', op: 'in', args: [0, 3] }, { not: { rows: earlier } }],
  });
  // @ts-expect-error columns are 'values' or 'categories'
  await pts.selectWhere('gene', 'gt', [2]);
  return high.count() + sel.count();
}

export async function labels(pts: Points, lasso: Selection): Promise<Int32Array> {
  await pts.assignLabel(lasso, 3);
  // @ts-expect-error labels are numbers
  await pts.assignLabel(lasso, 'tumor');
  return pts.readCategories();
}

export async function seriesDownsample(x: Float64Array, y: Float64Array): Promise<Uint32Array> {
  const alg: DownsampleAlgorithm = 'minmax-lttb';
  const opts: DownsampleOptions = { algorithm: alg, xRange: [0, 10], neighbors: true, minmaxRatio: 4, backend: 'wasm' };
  const idx: Uint32Array = await downsample(x, y, 200, opts);
  // @ts-expect-error no webgpu backend for downsample
  await downsample(x, y, 200, { backend: 'webgpu' });
  return idx;
}

export async function zonal(pts: Points, frame: ArrayBuffer, rows: Selection): Promise<number> {
  const { uploadZones, decodeZonal, zonalColors } = await import('@holoviz/datashader-js');
  const zones = await uploadZones({ type: 'FeatureCollection', features: [] }, { coordinates: 'lnglat', maxCells: 1 << 20 });
  const mean: Float64Array = await zones.aggregate(pts, { agg: 'mean', selection: rows, timeWindow: [new Date(0), null] });
  // @ts-expect-error not a zonal reduction
  await zones.aggregate(pts, { agg: 'entropy' });
  const located: Int32Array = await zones.locate(pts);
  const fromBuffers = await uploadZones({ coords: [0, 0, 1, 0, 1, 1, 0, 0], ringOffsets: [0, 4], polygonOffsets: [0, 1] });
  const server: { values: Float64Array; id: bigint; ncat: number } = await decodeZonal(frame);
  const colors: Uint8ClampedArray = zonalColors(server.values, { agg: 'count', how: 'log', cmap: 'fire' });
  const extent: number[] | null = zones.extent;
  zones.destroy();
  return mean.length + located.length + fromBuffers.length + colors.length + (extent?.length ?? 0);
}
