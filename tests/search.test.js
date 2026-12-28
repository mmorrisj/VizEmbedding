// Run with: npm test   (or: node --test). Needs Node 18 or newer and no installed packages.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { findMatches } from '../search.js';

const NAMES = ['acrobat', 'Bat', 'battery', 'crane', 'BAT', 'fruit bat', 'c++ (basics)'];

test('finds every item containing the text: exact names first, then those starting with it', () => {
  assert.deepEqual(findMatches(NAMES, 'bat'), [1, 4, 2, 0, 5]);
});

test('ignores case and surrounding spaces', () => {
  assert.deepEqual(findMatches(NAMES, '  CRANE '), [3]);
});

test('treats the text literally, not as a pattern', () => {
  assert.deepEqual(findMatches(NAMES, 'c++ ('), [6]);
  assert.deepEqual(findMatches(NAMES, '.*'), []);
});

test('an empty search is no search, unlike one that finds nothing', () => {
  assert.equal(findMatches(NAMES, '   '), null);
  assert.deepEqual(findMatches(NAMES, 'zebra'), []);
});
