// Run with: npm test   (or: node --test). Needs Node 18 or newer and no installed packages.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { distanceToFit } from '../view.js';

const HALF_FOV_TAN = Math.tan((25 * Math.PI) / 180);

/** Radius in px of a ball as seen from `distance`: its outline touches the view cone, not its equator. */
const drawnRadius = (radius, distance, height) =>
  (Math.tan(Math.asin(radius / distance)) / HALF_FOV_TAN) * (height / 2);

test('a ball exactly fills the smaller side of the free space', () => {
  for (const [freeWidth, freeHeight, height] of [[390, 385, 664], [320, 330, 568], [978, 800, 800]]) {
    const distance = distanceToFit(45, freeWidth, freeHeight, height, HALF_FOV_TAN);
    assert.ok(Math.abs(drawnRadius(45, distance, height) - Math.min(freeWidth, freeHeight) / 2) < 1e-6);
  }
});

test('less free space needs more distance', () => {
  const distances = [800, 400, 200].map((width) => distanceToFit(45, width, 800, 800, HALF_FOV_TAN));
  assert.ok(distances[0] < distances[1] && distances[1] < distances[2]);
});
