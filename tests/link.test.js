// Run with: npm test   (or: node --test). Needs Node 18 or newer and no installed packages.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { linkTo, readLink } from '../link.js';

const WORDS = ['bat', 'crane', 'bat', 'R&D = 100% #1?', 'été +1', 'bat'];

test('every item in either layout can be linked to and found again', () => {
  for (const layout of ['tsne', 'pca']) {
    for (let index = -1; index < WORDS.length; index++) {
      assert.deepEqual(readLink(linkTo(WORDS, index, layout), WORDS), { index, layout, missing: false });
    }
  }
});

test('links are short and readable, and the starting view needs none', () => {
  assert.equal(linkTo(WORDS, -1, 'tsne'), '');
  assert.equal(linkTo(WORDS, 1, 'tsne'), '#item=crane');
  assert.equal(linkTo(WORDS, 1, 'pca'), '#item=crane&view=raw');
  assert.equal(linkTo(WORDS, 2, 'tsne'), '#item=bat&copy=2');
});

test('a link follows the name when the map is rebuilt in another order', () => {
  assert.equal(readLink(linkTo(WORDS, 1, 'tsne'), ['new', 'crane 2', 'crane']).index, 2);
});

test('an item that is not on the map is reported, not guessed', () => {
  for (const hash of ['#item=cran', '#item=bat&copy=4', '#item=bat&copy=x', '#item=']) {
    assert.deepEqual(readLink(hash, WORDS), { index: -1, layout: 'tsne', missing: true });
  }
});

test('anything else in the address is ignored', () => {
  for (const hash of ['', '#', '#section', '#view=other', '#%']) {
    assert.deepEqual(readLink(hash, WORDS), { index: -1, layout: 'tsne', missing: false });
  }
});
