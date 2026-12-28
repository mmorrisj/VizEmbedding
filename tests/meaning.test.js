// Run with: npm test   (or: node --test). Needs Node 18 or newer and no installed packages.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { closestItems } from '../meaning.js';

const VECTORS = Int8Array.of(127, 0, 0, 127, 76, 102, -127, 0); // four items, two dimensions

test('finds the items whose vectors point most nearly the same way, closest first', () => {
  const found = closestItems([1, 0], VECTORS, 3);
  assert.deepEqual(found.map((item) => item.index), [0, 2, 1]);
  assert.deepEqual(found.map((item) => item.similarity.toFixed(2)), ['1.00', '0.60', '0.00']);
});

test('returns every item when there are fewer than asked for', () => {
  assert.equal(closestItems([0, 1], VECTORS, 10).length, 4);
});

test('refuses vectors from a model of another size', () => {
  assert.throws(() => closestItems([1, 0, 0], VECTORS, 3), /do not match/);
});
