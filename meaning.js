// Search by meaning: runs the embedding model in the browser and compares its output with the items'
// stored vectors. Imported by app.js; closestItems is pure and tested by tests/meaning.test.js.

const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';
// A browser version of the model that made the vectors. Keep in step with DEFAULT_MODEL in embed.py.
const SEARCH_MODEL = 'Xenova/all-MiniLM-L6-v2';
const SEARCH_MODEL_REVISION = '751bff37182d3f1213fa05d7196b954e230abad9';
export const MODEL_MEGABYTES = 30; // roughly what loading it downloads, with the library that runs it
const VECTOR_SCALE = 127; // vectors are stored as 8-bit integers

/**
 * Download the model, which the browser may keep, and return a function giving a promise
 * of a text's unit vector. Calls onProgress with the number of bytes loaded so far.
 */
export async function loadEmbedder(onProgress) {
  const { env, pipeline } = await import(TRANSFORMERS_URL);
  env.remotePathTemplate = `{model}/resolve/${SEARCH_MODEL_REVISION}/`; // pins every file, config included
  const loaded = {};
  const model = await pipeline('feature-extraction', SEARCH_MODEL, {
    dtype: 'q8',
    device: 'wasm',
    progress_callback: (event) => {
      if (event.status !== 'progress') return;
      loaded[event.file] = event.loaded;
      onProgress(Object.values(loaded).reduce((sum, bytes) => sum + bytes, 0));
    },
  });
  return async (text) => (await model(text, { pooling: 'mean', normalize: true })).data;
}

/** The `limit` items closest to the unit vector `wanted`, as [{index, similarity}], closest first. */
export function closestItems(wanted, vectors, limit) {
  const dims = wanted.length;
  if (vectors.length % dims) throw new Error('The search model and the stored vectors do not match.');
  const items = Array.from({ length: vectors.length / dims }, (_, index) => {
    let sum = 0;
    for (let d = 0; d < dims; d++) sum += wanted[d] * vectors[index * dims + d];
    return { index, similarity: sum / VECTOR_SCALE };
  });
  return items.sort((a, b) => b.similarity - a.similarity).slice(0, limit);
}
