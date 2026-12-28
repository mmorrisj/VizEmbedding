// Run with: npm test   (or: node --test). Needs Node 18 or newer and no installed packages.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { SIMILARITY_SCALE, datasetFromBinary, datasetFromJson, fetchDataset } from '../dataset.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');

const JSON_DATA = {
  model: 'm',
  dims: 4,
  groups: ['a', 'b'],
  words: ['x', 'é y', 'z'],
  group: [0, 1, 1],
  tsne: [[1.5, -2.25, 3], [0.1, 0.2, 0.3], [4, 5, 6]],
  pca: [[9, 8, 7], [6, 5, 4], [3, 2, 1]],
  kept: { tsne: 0.6, pca: 0.3 },
  nn: [[[1, 0.445], [2, -0.1]], [[0, 0.445], [2, 0.3]], [[1, 0.3], [0, -0.1]]],
};

/** The manifest and buffers a split build would produce for a dataset. */
function splitOf(dataset) {
  const files = { words: 'words.json', group: 'g.bin', tsne: 't.bin', pca: 'p.bin', neighborIndex: 'i.bin', neighborSimilarity: 's.bin' };
  const { model, dims, groups, colors, mixed, kept, method, autoGroups, count, neighborCount } = dataset;
  const manifest = { version: 1, count, neighborCount, model, dims, groups, colors, mixed, kept, method, autoGroups, files };
  const buffers = {
    group: dataset.group.slice().buffer,
    tsne: dataset.layouts.tsne.slice().buffer,
    pca: dataset.layouts.pca.slice().buffer,
    neighborIndex: dataset.neighborIndex.slice().buffer,
    neighborSimilarity: dataset.neighborSimilarity.slice().buffer,
  };
  return { manifest, buffers };
}

test('datasetFromJson flattens the data into typed arrays', () => {
  const dataset = datasetFromJson(JSON_DATA);
  assert.equal(dataset.count, 3);
  assert.equal(dataset.neighborCount, 2);
  assert.deepEqual(dataset.group, Uint16Array.of(0, 1, 1));
  assert.deepEqual(dataset.layouts.tsne, Float32Array.of(1.5, -2.25, 3, 0.1, 0.2, 0.3, 4, 5, 6));
  assert.deepEqual(dataset.layouts.pca, Float32Array.of(9, 8, 7, 6, 5, 4, 3, 2, 1));
  assert.deepEqual(dataset.neighborIndex, Uint32Array.of(1, 2, 0, 2, 1, 0));
  assert.deepEqual(dataset.neighborSimilarity, Int16Array.of(445, -100, 445, 300, 300, -100));
  assert.equal(dataset.words, JSON_DATA.words);
});

test('similarities survive the round trip to thousandths exactly', () => {
  const dataset = datasetFromJson(JSON_DATA);
  assert.equal(dataset.neighborSimilarity[0] / SIMILARITY_SCALE, 0.445);
  assert.equal((dataset.neighborSimilarity[0] / SIMILARITY_SCALE).toFixed(2), (0.445).toFixed(2));
});

test('colors and mixed default when the data predates them', () => {
  const dataset = datasetFromJson(JSON_DATA);
  assert.deepEqual(dataset.colors, [null, null]);
  assert.deepEqual(dataset.mixed, [false, false]);
  assert.equal(dataset.method, 'tsne');
  assert.equal(dataset.autoGroups, false);
  assert.equal(datasetFromJson({ ...JSON_DATA, autoGroups: true }).autoGroups, true);
  assert.equal(datasetFromJson({ ...JSON_DATA, method: 'umap' }).method, 'umap');
  const explicit = datasetFromJson({ ...JSON_DATA, colors: ['#112233', null], mixed: [false, true] });
  assert.deepEqual(explicit.colors, ['#112233', null]);
  assert.deepEqual(explicit.mixed, [false, true]);
});

test('datasetFromBinary gives the same dataset as datasetFromJson', () => {
  const expected = datasetFromJson(JSON_DATA);
  const { manifest, buffers } = splitOf(expected);
  assert.deepEqual(datasetFromBinary(manifest, JSON_DATA.words, buffers), expected);
});

test('datasetFromBinary rejects files that do not match the manifest', () => {
  const { manifest, buffers } = splitOf(datasetFromJson(JSON_DATA));
  assert.throws(() => datasetFromBinary(manifest, ['x'], buffers), /words: expected 3 entries, got 1/);
  assert.throws(() => datasetFromBinary(manifest, JSON_DATA.words, { ...buffers, tsne: new ArrayBuffer(8) }), /t\.bin: expected 36 bytes, got 8/);
  assert.throws(() => datasetFromBinary(manifest, JSON_DATA.words, { ...buffers, pca: undefined }), /p\.bin: expected 36 bytes, got nothing/);
  assert.throws(() => datasetFromBinary({ ...manifest, version: 2 }, JSON_DATA.words, buffers), /Unsupported data manifest version: 2/);
});

test('fetchDataset resolves file names relative to the manifest', async () => {
  const expected = datasetFromJson(JSON_DATA);
  const { manifest, buffers } = splitOf(expected);
  const base = 'https://example.test/maps/data/';
  const served = {
    [`${base}manifest.json`]: manifest,
    [`${base}words.json`]: JSON_DATA.words,
    ...Object.fromEntries(Object.entries(buffers).map(([key, buffer]) => [base + manifest.files[key], buffer])),
  };
  const requested = [];
  const fakeFetch = async (url) => {
    requested.push(url);
    const body = served[url];
    return { ok: body !== undefined, status: body === undefined ? 404 : 200, json: async () => body, arrayBuffer: async () => body };
  };
  assert.deepEqual(await fetchDataset(`${base}manifest.json`, fakeFetch), expected);
  assert.equal(requested.length, 7);

  delete served[`${base}t.bin`];
  await assert.rejects(fetchDataset(`${base}manifest.json`, fakeFetch), /Could not load https:\/\/example\.test\/maps\/data\/t\.bin \(HTTP 404\)/);
});

test('the files python build.py --split writes load to the same dataset as data.json', async () => {
  const out = mkdtempSync(join(tmpdir(), 'vizembedding-'));
  try {
    const python = process.platform === 'win32' ? 'python' : 'python3';
    const run = spawnSync(python, ['build.py', '--split', '--out', out], { cwd: ROOT, encoding: 'utf8' });
    assert.equal(run.status, 0, run.stderr || String(run.error));
    const read = (name) => readFileSync(join(out, 'data', name));
    const exact = (file) => file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
    const readFile = async (url) => {
      const file = read(url.split('/').pop());
      return { ok: true, status: 200, json: async () => JSON.parse(file), arrayBuffer: async () => exact(file) };
    };
    const load = async ({ loadVectors, loadDetails, ...rest }) => ({ ...rest, vectors: await loadVectors?.(), details: await loadDetails?.() });
    const expected = datasetFromJson(JSON.parse(readFileSync(join(ROOT, 'data.json'))));
    assert.ok(expected.loadVectors, 'the word map can be searched by meaning');
    assert.deepEqual(await load(await fetchDataset('https://example.test/data/manifest.json', readFile)), await load(expected));
  } finally {
    rmSync(out, { recursive: true, force: true });
  }
});

const DETAILS = { columns: ['text'], rows: [['one'], ['two'], ['']] };

test('details are optional and come with inlined data', async () => {
  assert.equal(datasetFromJson(JSON_DATA).loadDetails, null);
  assert.deepEqual(await datasetFromJson({ ...JSON_DATA, details: DETAILS }).loadDetails(), DETAILS);
});

test('a split map fetches its details only when they are asked for', async () => {
  const { manifest, buffers } = splitOf(datasetFromJson(JSON_DATA));
  manifest.files.details = 'details.json';
  const base = 'https://example.test/data/';
  const served = { 'manifest.json': manifest, 'words.json': JSON_DATA.words, 'details.json': DETAILS };
  for (const [key, buffer] of Object.entries(buffers)) served[manifest.files[key]] = buffer;
  const requested = [];
  const fakeFetch = async (url) => {
    requested.push(url);
    const body = served[url.slice(base.length)];
    return { ok: body !== undefined, status: 404, json: async () => body, arrayBuffer: async () => body };
  };
  const dataset = await fetchDataset(`${base}manifest.json`, fakeFetch);
  assert.ok(!requested.includes(`${base}details.json`));
  assert.deepEqual(await dataset.loadDetails(), DETAILS);
  delete served['details.json'];
  await assert.rejects(dataset.loadDetails(), /details\.json \(HTTP 404\)/);
});

test('vectors are optional, and load on request from either build', async () => {
  const bytes = Int8Array.of(127, -127, 0, 5, 1, 2, 3, 4, -1, -2, -3, -4);
  assert.equal(datasetFromJson(JSON_DATA).loadVectors, null);
  const inlined = datasetFromJson({ ...JSON_DATA, vectors: Buffer.from(bytes.buffer).toString('base64') });
  assert.deepEqual(await inlined.loadVectors(), bytes);

  const { manifest, buffers } = splitOf(datasetFromJson(JSON_DATA));
  manifest.files.vectors = 'v.bin';
  const served = { 'manifest.json': manifest, 'words.json': JSON_DATA.words, 'v.bin': bytes.buffer };
  for (const [key, buffer] of Object.entries(buffers)) served[manifest.files[key]] = buffer;
  const requested = [];
  const fakeFetch = async (url) => {
    const name = url.split('/').pop();
    requested.push(name);
    return { ok: true, status: 200, json: async () => served[name], arrayBuffer: async () => served[name] };
  };
  const split = await fetchDataset('https://example.test/data/manifest.json', fakeFetch);
  assert.ok(!requested.includes('v.bin'));
  assert.deepEqual(await split.loadVectors(), bytes);
});
