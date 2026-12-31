// Run with: npm test   (or: node --test). Needs Node 18 or newer and no installed packages.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { fitLabel, MAX_LABEL } from '../labels.js';

const TITLE = 'Australian rules football: West Gippsland Latrobe Football League Grand Final';

test('a short name with room is left alone', () => {
  assert.deepEqual(fitLabel('jaguar', 100, () => 7, 0, 400, false), { text: 'jaguar', x: 100 });
  assert.deepEqual(fitLabel('jaguar', 100, () => 7, 0, 400, true), { text: 'jaguar', x: 100 });
});

test('a long name is shortened even when there is room', () => {
  const { text, x } = fitLabel(TITLE, 100, () => 7, 0, 2000, false);
  assert.equal(x, 100);
  assert.ok(text.length <= MAX_LABEL && text.endsWith('…'));
  assert.ok(TITLE.startsWith(text.slice(0, -1)));
});

test('a long name near the edge is shortened to the room left', () => {
  const { text, x } = fitLabel(TITLE, 260, () => 7, 0, 400, false);
  assert.ok(x + text.length * 7 <= 400);
  assert.ok(text.endsWith('…'));
});

test('no space is left before the ellipsis', () => {
  assert.equal(fitLabel('Pluto loses planet status', 0, () => 10, 0, 130, false).text, 'Pluto loses…');
});

test('a name with hardly any room is skipped', () => {
  assert.equal(fitLabel(TITLE, 370, () => 7, 0, 400, false), null);
  assert.equal(fitLabel('jaguar', 380, () => 7, 0, 400, false), null);
});

test('a kept name moves left to stay whole', () => {
  assert.deepEqual(fitLabel(TITLE, 900, () => 8, 300, 1200, true), { text: TITLE, x: 1200 - TITLE.length * 8 });
});

test('a kept name is shortened only when the whole screen is too narrow', () => {
  const { text, x } = fitLabel(TITLE, 200, () => 8, 0, 390, true);
  assert.ok(text.length > MAX_LABEL && text.endsWith('…'));
  assert.ok(x >= 0 && x + text.length * 8 <= 390);
});

test('letters are measured, so a name of wide letters is cut shorter', () => {
  const widthOf = (letter) => (letter === letter.toUpperCase() ? 11 : 6);
  const measure = (text) => [...text].reduce((sum, letter) => sum + widthOf(letter), 0);
  const lower = fitLabel(TITLE.toLowerCase(), 8, widthOf, 8, 382, true);
  const upper = fitLabel(TITLE.toUpperCase(), 8, widthOf, 8, 382, true);
  assert.ok(upper.text.length < lower.text.length);
  for (const { text, x } of [lower, upper]) assert.ok(x >= 8 && x + measure(text) <= 382);
});
