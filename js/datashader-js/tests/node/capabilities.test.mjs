// The capability report in Node: no WebGPU, WASM SIMD and threads, and a timed download.
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { createServer } from 'node:http';
import { test } from 'node:test';

const entries = ['../../src/datashader.js', '../../dist/datashader.mjs'];

async function serve(bytes, delayMs = 0) {
  const body = new Uint8Array(bytes);
  const srv = createServer((req, res) => {
    if (req.url !== '/probe.bin') {
      res.writeHead(404).end('missing');
      return;
    }
    setTimeout(() => {
      res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': body.length });
      res.end(body);
    }, delayMs);
  });
  await new Promise((resolve) => srv.listen(0, '127.0.0.1', resolve));
  return { url: `http://127.0.0.1:${srv.address().port}`, close: () => srv.close() };
}

for (const entry of entries) {
  const url = new URL(entry, import.meta.url);
  test(`${entry}: capabilities without a GPU`, { skip: !existsSync(url) && 'not built' }, async () => {
    const ds = await import(url);
    const caps = await ds.capabilities();
    assert.equal(caps.version, ds.CAPABILITIES_VERSION);
    assert.equal(caps.webgpu, null);
    assert.deepEqual(caps.wasm, { available: true, simd: true, threads: true });
    assert.ok(caps.hardware_concurrency >= 1);
    assert.ok(caps.backends.includes('cpu'));
    assert.equal(caps.device_memory_gb, null);
    // The report goes over the wire as JSON unchanged.
    assert.deepEqual(JSON.parse(JSON.stringify(caps)), caps);
  });
}

test('measureBandwidth times a download and capabilities uses it', async () => {
  const ds = await import('../../src/datashader.js');
  const srv = await serve(4 * 2 ** 20);
  try {
    const bw = await ds.measureBandwidth(`${srv.url}/probe.bin`);
    assert.equal(bw.source, 'measured');
    assert.equal(bw.bytes, 4 * 2 ** 20);
    assert.ok(bw.mbps > 0 && Number.isFinite(bw.mbps));
    const caps = await ds.capabilities({ bandwidthUrl: `${srv.url}/probe.bin` });
    assert.equal(caps.bandwidth.source, 'measured');
    assert.equal(caps.bandwidth.bytes, 4 * 2 ** 20);
    assert.equal(await ds.measureBandwidth(`${srv.url}/missing`), null);
    // A failed probe falls back instead of failing the report.
    const off = await ds.capabilities({ bandwidthUrl: 'http://127.0.0.1:1/probe.bin' });
    assert.notEqual(off.bandwidth?.source, 'measured');
  } finally {
    srv.close();
  }
});

test('measureBandwidth counts the wait for a small probe that arrives in one chunk', async () => {
  const ds = await import('../../src/datashader.js');
  const srv = await serve(16 * 1024, 100);
  try {
    const bw = await ds.measureBandwidth(`${srv.url}/probe.bin`);
    assert.ok(bw.ms >= 90, `ms=${bw.ms}`);
    // 16 KB in at least 90 ms is under 1.5 Mbps, not a timer-resolution artefact.
    assert.ok(bw.mbps < 1.5, `mbps=${bw.mbps}`);
  } finally {
    srv.close();
  }
});

test('isLoopback recognizes the hosts of this machine', async () => {
  const { isLoopback } = await import('../../src/capabilities.js');
  for (const h of ['localhost', 'LOCALHOST', 'app.localhost', '127.0.0.1', '127.1.2.3', '[::1]', '::1']) {
    assert.equal(isLoopback(h), true, h);
  }
  for (const h of ['example.com', '192.168.1.10', '10.0.0.1', '127.0.0.1.example.com', 'localhost.example.com']) {
    assert.equal(isLoopback(h), false, h);
  }
  assert.equal(isLoopback(''), null);
  assert.equal(isLoopback(undefined), null);
});
