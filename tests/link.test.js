// Run with: npm test   (or: node --test). Needs Node 18 or newer and no installed packages.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { linkTo, readLink } from '../link.js';

const WORDS = ['bat', 'crane', 'bat', 'R&D = 100% #1?', 'été +1', 'bat'];
const START = { index: -1, layout: 'tsne', search: '', byMeaning: false }; // what the page shows at first

test('every item in either layout, with or without a search, can be linked to and found again', () => {
  const searches = [{}, { search: 'something to eat' }, { search: 'R&D = 100% #1? +é', byMeaning: true }];
  for (const layout of ['tsne', 'pca']) {
    for (const search of searches) {
      for (let index = -1; index < WORDS.length; index++) {
        const view = { ...START, ...search, layout, index };
        assert.deepEqual(readLink(linkTo(WORDS, view), WORDS), { ...view, missing: false });
      }
    }
  }
});

test('links are short and readable, and the starting view needs none', () => {
  const link = (view) => linkTo(WORDS, { ...START, ...view });
  assert.equal(link({}), '');
  assert.equal(link({ index: 1 }), '#item=crane');
  assert.equal(link({ index: 1, layout: 'pca' }), '#item=crane&view=raw');
  assert.equal(link({ index: 2 }), '#item=bat&copy=2');
  assert.equal(link({ search: ' to eat ' }), '#search=to+eat');
  assert.equal(link({ search: 'to eat', byMeaning: true }), '#search=to+eat&by=meaning');
});

test('a blank search is left out, whatever kind it is', () => {
  assert.equal(linkTo(WORDS, { ...START, search: '  ', byMeaning: true }), '');
  assert.deepEqual(readLink('#search=+&by=meaning', WORDS), { ...START, missing: false });
});

test('a link follows the name when the map is rebuilt in another order', () => {
  assert.equal(readLink(linkTo(WORDS, { ...START, index: 1 }), ['new', 'crane 2', 'crane']).index, 2);
});

test('an item that is not on the map is reported, not guessed', () => {
  for (const hash of ['#item=cran', '#item=bat&copy=4', '#item=bat&copy=x', '#item=']) {
    assert.deepEqual(readLink(hash, WORDS), { ...START, missing: true });
  }
});

test('anything else in the address is ignored', () => {
  for (const hash of ['', '#', '#section', '#view=other', '#by=meaning', '#%']) {
    assert.deepEqual(readLink(hash, WORDS), { ...START, missing: false });
  }
});
