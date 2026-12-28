// Loads the map's data into one in-memory shape built on typed arrays, whichever way it was built:
// inlined in the page as JSON (python build.py), or as binary files beside it (python build.py --split).
// Pure functions with no three.js or DOM dependency; tested by tests/dataset.test.js.
//
// A dataset is:
//   model, dims, groups, colors, mixed, kept, words   metadata, as in data.json
//   count, neighborCount                              numbers of points and of neighbours per point
//   method              'tsne' or 'umap': what made layouts.tsne, the neighbourhood layout
//   autoGroups          true if embed.py found the groups, false if they came with the data
//   group               Uint16Array, group index per point
//   layouts             { tsne, pca }: Float32Array each, x y z per point
//   neighborIndex       Uint32Array, neighborCount indices per point, nearest first
//   neighborSimilarity  Int16Array, cosine similarity in thousandths, parallel to neighborIndex
//   loadDetails         null, or a function giving a promise of { columns, rows }: texts to show per point
//   loadVectors         null, or a function giving a promise of an Int8Array: dims values per point, for meaning.js

export const SIMILARITY_SCALE = 1000;
export const LAYOUT_NAMES = ['tsne', 'pca'];

// One entry per binary file: the manifest key, its array type, and how many values each point has.
const BINARY_FIELDS = [
  ['group', Uint16Array, () => 1],
  ['tsne', Float32Array, () => 3],
  ['pca', Float32Array, () => 3],
  ['neighborIndex', Uint32Array, (k) => k],
  ['neighborSimilarity', Int16Array, (k) => k],
];

function metadataOf(source) {
  const { model, dims, groups, kept } = source;
  return {
    model,
    dims,
    groups,
    colors: source.colors ?? groups.map(() => null),
    mixed: source.mixed ?? groups.map(() => false),
    kept,
    method: source.method ?? 'tsne',
    autoGroups: source.autoGroups ?? false,
  };
}

/** Build a dataset from the parsed contents of data.json. */
export function datasetFromJson(json) {
  const count = json.words.length;
  const neighborCount = json.nn[0].length;
  const neighborIndex = new Uint32Array(count * neighborCount);
  const neighborSimilarity = new Int16Array(count * neighborCount);
  json.nn.forEach((row, i) => {
    row.forEach(([j, similarity], k) => {
      neighborIndex[i * neighborCount + k] = j;
      neighborSimilarity[i * neighborCount + k] = Math.round(similarity * SIMILARITY_SCALE);
    });
  });
  return {
    ...metadataOf(json),
    words: json.words,
    count,
    neighborCount,
    group: Uint16Array.from(json.group),
    layouts: { tsne: new Float32Array(json.tsne.flat()), pca: new Float32Array(json.pca.flat()) },
    neighborIndex,
    neighborSimilarity,
    loadDetails: json.details ? async () => json.details : null,
    loadVectors: json.vectors ? async () => Int8Array.from(atob(json.vectors), (c) => c.charCodeAt(0)) : null,
  };
}

/**
 * Build a dataset from a manifest, the words list and one ArrayBuffer per binary file
 * (keyed like manifest.files). Throws if a file's size does not match the manifest.
 */
export function datasetFromBinary(manifest, words, buffers) {
  if (manifest.version !== 1) throw new Error(`Unsupported data manifest version: ${manifest.version}`);
  const { count, neighborCount } = manifest;
  if (words.length !== count) throw new Error(`words: expected ${count} entries, got ${words.length}`);
  const arrays = {};
  for (const [key, ArrayType, perPoint] of BINARY_FIELDS) {
    const expected = count * perPoint(neighborCount) * ArrayType.BYTES_PER_ELEMENT;
    const buffer = buffers[key];
    if (!buffer || buffer.byteLength !== expected) {
      throw new Error(`${manifest.files[key]}: expected ${expected} bytes, got ${buffer ? buffer.byteLength : 'nothing'}`);
    }
    arrays[key] = new ArrayType(buffer);
  }
  return {
    ...metadataOf(manifest),
    words,
    count,
    neighborCount,
    group: arrays.group,
    layouts: { tsne: arrays.tsne, pca: arrays.pca },
    neighborIndex: arrays.neighborIndex,
    neighborSimilarity: arrays.neighborSimilarity,
    loadDetails: null,
    loadVectors: null,
  };
}

/** Fetch a split dataset. File names in the manifest are resolved relative to the manifest's URL. */
export async function fetchDataset(manifestUrl, fetchFile = fetch) {
  const get = async (url) => {
    const response = await fetchFile(url);
    if (!response.ok) throw new Error(`Could not load ${url} (HTTP ${response.status})`);
    return response;
  };
  const base = new URL(manifestUrl, globalThis.location?.href);
  const manifest = await (await get(base.href)).json();
  const urlOf = (key) => new URL(manifest.files[key], base).href;
  const [words, ...loaded] = await Promise.all([
    get(urlOf('words')).then((response) => response.json()),
    ...BINARY_FIELDS.map(([key]) => get(urlOf(key)).then((response) => response.arrayBuffer())),
  ]);
  const buffers = Object.fromEntries(BINARY_FIELDS.map(([key], n) => [key, loaded[n]]));
  const dataset = datasetFromBinary(manifest, words, buffers);
  if (manifest.files.details) dataset.loadDetails = async () => (await get(urlOf('details'))).json();
  if (manifest.files.vectors) dataset.loadVectors = async () => new Int8Array(await (await get(urlOf('vectors'))).arrayBuffer());
  return dataset;
}
