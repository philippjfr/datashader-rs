// What this browser can aggregate locally, reported to a server so it can decide whether
// points are sent to the client or aggregated on the server. Plain JSON with snake_case keys,
// versioned by CAPABILITIES_VERSION; consumers ignore keys they do not know.

import { backends } from './datashader.js';

/** Bumped when a key changes meaning or is removed; added keys keep the version. */
export const CAPABILITIES_VERSION = 1;

// Smallest valid modules using a SIMD instruction and a shared memory with an atomic,
// as in wasm-feature-detect.
const WASM_SIMD = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
]);
const WASM_THREADS = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 3, 2, 1, 0, 5, 4, 1, 3, 1, 1, 10, 11, 1, 9, 0, 65, 0, 254, 16, 2,
  0, 26, 11,
]);

const GPU_LIMITS = [
  'maxBufferSize',
  'maxStorageBufferBindingSize',
  'maxStorageBuffersPerShaderStage',
  'maxComputeWorkgroupsPerDimension',
  'maxComputeInvocationsPerWorkgroup',
  'maxComputeWorkgroupStorageSize',
];

// Resources smaller than this are dominated by latency, not throughput.
const MIN_TIMED_BYTES = 64 * 1024;

/**
 * @typedef {object} GpuCapabilities
 * @property {string | null} vendor
 * @property {string | null} architecture
 * @property {string | null} device
 * @property {string | null} description
 * @property {boolean} is_fallback_adapter True for a software adapter (SwiftShader).
 * @property {string[]} features
 * @property {Record<string, number>} limits Adapter limits in snake_case, e.g.
 *   max_storage_buffer_binding_size; datashader-js requests the binding and buffer size limits
 *   as its device maxima.
 */

/**
 * @typedef {object} BandwidthEstimate
 * @property {number} mbps Megabits per second.
 * @property {number | null} bytes Bytes the estimate was measured over.
 * @property {number | null} ms Milliseconds the transfer took.
 * @property {'measured' | 'resource-timing' | 'network-information'} source 'measured' timed
 *   a fetch of `bandwidthUrl`; 'resource-timing' the page's own larger downloads;
 *   'network-information' is the browser's `navigator.connection.downlink` hint (Chromium,
 *   capped at 10 Mbps).
 */

/**
 * @typedef {object} Capabilities
 * @property {number} version {@link CAPABILITIES_VERSION}.
 * @property {string | null} user_agent
 * @property {GpuCapabilities | null} webgpu Null when WebGPU or an adapter is unavailable.
 * @property {number | null} device_memory_gb `navigator.deviceMemory`: approximate RAM in
 *   GiB, rounded to a power of two and capped by the browser, so a lower bound on large
 *   machines (Chromium only).
 * @property {number | null} js_heap_limit_bytes `performance.memory.jsHeapSizeLimit`
 *   (Chromium only).
 * @property {number | null} hardware_concurrency Logical cores.
 * @property {boolean | null} cross_origin_isolated Needed for SharedArrayBuffer in browsers.
 * @property {{available: boolean, simd: boolean, threads: boolean}} wasm `threads` means
 *   threaded WASM could run here: shared memory validates and SharedArrayBuffer is usable.
 * @property {string[]} backends datashader-js backends registered on this page.
 * @property {{effective_type: string | null, downlink_mbps: number | null, rtt_ms: number | null,
 *   save_data: boolean | null} | null} network `navigator.connection` hints, when present.
 * @property {boolean | null} loopback The page was served from a loopback host (localhost,
 *   127.0.0.0/8, ::1), so the network hint says nothing about the link to the server; null
 *   outside a page.
 * @property {BandwidthEstimate | null} bandwidth Best available estimate of download speed
 *   from the server, or null when nothing could be measured. The network hint is only used
 *   when nothing was timed and the page is not served from loopback.
 */

/**
 * @typedef {object} CapabilitiesOptions
 * @property {string} [bandwidthUrl] Fetched once (without cache) and timed for the
 *   bandwidth estimate. Without it the estimate comes from the page's resource timings.
 * @property {number} [bandwidthTimeoutMs=5000] Abort the timed fetch after this long; the
 *   bytes received so far still count.
 */

/**
 * Probe what this browser offers for local aggregation: WebGPU adapter and limits, memory,
 * cores, WASM SIMD and threads, and a bandwidth estimate. Requests an adapter but no device.
 * Never throws; probes that fail report null.
 * @param {CapabilitiesOptions} [options]
 * @returns {Promise<Capabilities>}
 */
export async function capabilities({ bandwidthUrl, bandwidthTimeoutMs = 5000 } = {}) {
  const nav = typeof navigator === 'undefined' ? null : /** @type {any} */ (navigator);
  const coi = /** @type {any} */ (globalThis).crossOriginIsolated;
  const [webgpu, bandwidth] = await Promise.all([
    gpuCapabilities(nav),
    bandwidthUrl ? measureBandwidth(bandwidthUrl, { timeoutMs: bandwidthTimeoutMs }).catch(() => null) : null,
  ]);
  const conn = nav?.connection;
  const network = conn
    ? {
        effective_type: conn.effectiveType ?? null,
        downlink_mbps: finiteOrNull(conn.downlink),
        rtt_ms: finiteOrNull(conn.rtt),
        save_data: typeof conn.saveData === 'boolean' ? conn.saveData : null,
      }
    : null;
  const loopback = isLoopback(/** @type {any} */ (globalThis).location?.hostname);
  return {
    version: CAPABILITIES_VERSION,
    user_agent: nav?.userAgent ?? null,
    webgpu,
    device_memory_gb: finiteOrNull(nav?.deviceMemory),
    js_heap_limit_bytes: finiteOrNull(/** @type {any} */ (globalThis).performance?.memory?.jsHeapSizeLimit),
    hardware_concurrency: finiteOrNull(nav?.hardwareConcurrency),
    cross_origin_isolated: typeof coi === 'boolean' ? coi : null,
    wasm: wasmCapabilities(coi),
    backends: backends(),
    network,
    loopback,
    bandwidth:
      bandwidth ??
      resourceTimingBandwidth() ??
      (network?.downlink_mbps && !loopback
        ? { mbps: network.downlink_mbps, bytes: null, ms: null, source: 'network-information' }
        : null),
  };
}

/**
 * Whether `hostname` (as in `location.hostname`) names this machine.
 * @param {unknown} hostname
 * @returns {boolean | null} Null without a hostname.
 */
export function isLoopback(hostname) {
  if (typeof hostname !== 'string' || hostname === '') return null;
  const h = hostname.toLowerCase().replace(/^\[|\]$/g, '');
  return h === 'localhost' || h.endsWith('.localhost') || h === '::1' || /^127(\.\d{1,3}){3}$/.test(h);
}

/**
 * Download `url` without the cache and return the throughput, timed from the request to the
 * last byte. A small probe that arrives in one chunk would otherwise read as near-instant;
 * counting the round trip errs low instead, which keeps a resolver from shipping points on
 * an inflated number. Probes of a few hundred KB and up are dominated by the transfer.
 * @param {string} url
 * @param {{timeoutMs?: number}} [options]
 * @returns {Promise<BandwidthEstimate | null>} Null when no bytes arrived.
 */
export async function measureBandwidth(url, { timeoutMs = 5000 } = {}) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  let bytes = 0;
  const t0 = performance.now();
  let t1 = t0;
  try {
    const res = await fetch(url, { cache: 'no-store', signal: ctrl.signal });
    if (!res.ok || !res.body) {
      await res.body?.cancel();
      return null;
    }
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      bytes += value.byteLength;
      t1 = performance.now();
    }
  } catch (e) {
    if (!(e instanceof Error && e.name === 'AbortError')) throw e;
  } finally {
    clearTimeout(timer);
  }
  return bytes > 0 ? throughput(bytes, t1 - t0, 'measured') : null;
}

/** @param {any} nav @returns {Promise<GpuCapabilities | null>} */
async function gpuCapabilities(nav) {
  try {
    const adapter = await nav?.gpu?.requestAdapter();
    if (!adapter) return null;
    const info = adapter.info ?? {};
    /** @type {Record<string, number>} */
    const limits = {};
    for (const k of GPU_LIMITS) {
      const v = adapter.limits[k];
      if (Number.isFinite(v)) limits[snake(k)] = v;
    }
    return {
      vendor: info.vendor || null,
      architecture: info.architecture || null,
      device: info.device || null,
      description: info.description || null,
      is_fallback_adapter: Boolean(info.isFallbackAdapter ?? adapter.isFallbackAdapter),
      features: [...adapter.features].sort(),
      limits,
    };
  } catch {
    return null;
  }
}

/** @param {unknown} coi */
function wasmCapabilities(coi) {
  const W = /** @type {any} */ (globalThis).WebAssembly;
  if (!W?.validate) return { available: false, simd: false, threads: false };
  const validates = (/** @type {Uint8Array} */ bytes) => {
    try {
      return W.validate(bytes);
    } catch {
      return false;
    }
  };
  // Outside browsers (Node, workers without the flag) crossOriginIsolated is undefined and
  // SharedArrayBuffer availability is the whole story.
  const sab = typeof SharedArrayBuffer !== 'undefined' && coi !== false;
  return { available: true, simd: validates(WASM_SIMD), threads: sab && validates(WASM_THREADS) };
}

/**
 * Throughput of the page's own larger same-origin (or Timing-Allow-Origin) downloads that
 * were not served from the cache, timed from the request to the last byte. Overlapping
 * downloads are summed, which errs low.
 * @returns {BandwidthEstimate | null}
 */
function resourceTimingBandwidth() {
  const perf = /** @type {any} */ (globalThis).performance;
  if (!perf?.getEntriesByType) return null;
  let bytes = 0;
  let ms = 0;
  for (const type of ['navigation', 'resource']) {
    for (const e of perf.getEntriesByType(type)) {
      // requestStart is 0 for cross-origin responses without Timing-Allow-Origin.
      if (!(e.transferSize >= MIN_TIMED_BYTES) || !(e.requestStart > 0)) continue;
      bytes += e.transferSize;
      ms += e.responseEnd - e.requestStart;
    }
  }
  return bytes > 0 ? throughput(bytes, ms, 'resource-timing') : null;
}

/**
 * @param {number} bytes
 * @param {number} ms
 * @param {BandwidthEstimate['source']} source
 * @returns {BandwidthEstimate}
 */
function throughput(bytes, ms, source) {
  // Timer resolution is coarsened to 0.1 ms or worse; a local transfer can read as 0.
  const t = Math.max(ms, 0.1);
  return { mbps: (bytes * 8) / (t * 1000), bytes, ms, source };
}

/** @param {unknown} v */
function finiteOrNull(v) {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

/** @param {string} s */
function snake(s) {
  return s.replace(/[A-Z]/g, (c) => `_${c.toLowerCase()}`);
}
