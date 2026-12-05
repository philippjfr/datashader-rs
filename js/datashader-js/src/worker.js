// datashader-js/worker: the 'worker' backend, datashader-wasm in a pool of Web Workers.
//
// Importing this module registers backend 'worker', which 'auto' tries after WebGPU and
// before the JS CPU loop. The workers start on first use, not at import.

import { MIN_SHARD_ROWS, WorkerPoints, registerWorkerBackend, terminateWorkers, workerInfo } from './worker_backend.js';

export { MIN_SHARD_ROWS, WorkerPoints, registerWorkerBackend, terminateWorkers, workerInfo };

/** @typedef {import('./worker_backend.js').WorkerInfo} WorkerInfo */
/** @typedef {import('./worker_backend.js').WorkerBackendOptions} WorkerBackendOptions */

registerWorkerBackend();
