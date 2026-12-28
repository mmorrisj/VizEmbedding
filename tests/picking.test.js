// Run with: npm test   (or: node --test). Needs Node 18 or newer and no installed packages.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { drawnRadius, matchSize, pickPoint, pointSizing } from '../picking.js';

const POINT_SCALE = 1000;
const PIXEL_RATIO = 1;
const { minPixels, minHitRadius } = pointSizing(1, PIXEL_RATIO); // full-size points

/**
 * Build a pickPoint view from readable point specs.
 * radius is the drawn radius wanted in CSS px; depth defaults to 100, alpha to 1 (highlighted).
 */
function viewOf(points) {
  const count = points.length;
  const view = {
    screen: new Float32Array(count * 3),
    viewDepth: new Float32Array(count),
    sizes: new Float32Array(count),
    alphas: new Float32Array(count),
    pointScale: POINT_SCALE,
    pixelRatio: PIXEL_RATIO,
    minPixels,
    minHitRadius,
  };
  points.forEach(({ x, y, radius = 10, depth = 100, alpha = 1, visible = true }, i) => {
    view.screen.set([x, y, visible ? depth : -1], i * 3);
    view.viewDepth[i] = depth;
    view.sizes[i] = radius * 2 * PIXEL_RATIO * depth / POINT_SCALE;
    view.alphas[i] = alpha;
  });
  return view;
}

const DIM = 0.13;

test('maps of up to 300 points are drawn at full size', () => {
  const full = { size: 2, activeSize: 3.2, minPixels: 5, minHitRadius: 5 };
  for (const count of [0, 1, 278, 300]) {
    for (const pixelRatio of [1, 2]) assert.deepEqual(pointSizing(count, pixelRatio), full);
  }
});

test('larger maps get smaller points, with floors and a selected point that stands out', () => {
  assert.ok(Math.abs(pointSizing(300 * 32, 1).size - 0.5) < 1e-9); // 32 ** 0.4 is 4
  let previous = pointSizing(300, 1);
  for (const count of [301, 5000, 50000, 1e6]) {
    const sizing = pointSizing(count, 1);
    assert.ok(sizing.size < previous.size);
    assert.ok(sizing.activeSize / sizing.size > previous.activeSize / previous.size);
    assert.ok(sizing.minPixels >= 2 && sizing.minHitRadius >= 2);
    previous = sizing;
  }
});

test('the smallest point is 2 CSS px wide whatever the screen density', () => {
  for (const pixelRatio of [1, 1.5, 2]) {
    const { size, minPixels } = pointSizing(1e6, pixelRatio);
    assert.equal(drawnRadius(size, 1, 1e6, pixelRatio, minPixels), 1);
  }
});

test('in a dense map the point under the pointer wins over a front one just beside it', () => {
  const points = [{ x: 100, y: 100, radius: 1, depth: 200 }, { x: 104, y: 100, radius: 1, depth: 50 }];
  assert.equal(pickPoint({ ...viewOf(points), ...pointSizing(50000, PIXEL_RATIO) }, 100, 100), 0);
});

test('drawnRadius follows size / depth and halves the diameter', () => {
  assert.equal(drawnRadius(2, 1000, 100, 1, 5), 10);
  assert.equal(drawnRadius(2, 1000, 50, 1, 5), 20);
});

test('drawnRadius clamps the diameter between minPixels and 90 device pixels', () => {
  assert.equal(drawnRadius(2, 1000, 1e6, 1, 5), 2.5);
  assert.equal(drawnRadius(2, 1000, 1e6, 1, 2), 1);
  assert.equal(drawnRadius(2, 1000, 1, 1, 5), 45);
});

test('drawnRadius converts device pixels to CSS pixels', () => {
  assert.equal(drawnRadius(2, 2000, 100, 2, 5), 10);
});

test('empty space picks nothing', () => {
  assert.equal(pickPoint(viewOf([{ x: 100, y: 100 }]), 400, 400), -1);
  assert.equal(pickPoint(viewOf([]), 0, 0), -1);
});

test('a pointer inside a disc picks that point, up to its edge', () => {
  const view = viewOf([{ x: 100, y: 100, radius: 10 }]);
  assert.equal(pickPoint(view, 100, 100), 0);
  assert.equal(pickPoint(view, 110, 100, 0), 0);
  assert.equal(pickPoint(view, 110.5, 100, 0), -1);
});

test('where discs overlap, the front-most wins even if another centre is nearer', () => {
  const back = { x: 100, y: 100, radius: 10, depth: 200 };
  const front = { x: 108, y: 100, radius: 10, depth: 50 };
  // (101, 100) is 1 px from the back point's centre and 7 px from the front one's.
  assert.equal(pickPoint(viewOf([back, front]), 101, 100), 1);
  assert.equal(pickPoint(viewOf([front, back]), 101, 100), 0, 'order in the arrays must not matter');
});

test('a point behind is picked where the front one does not cover it', () => {
  const view = viewOf([{ x: 100, y: 100, depth: 200 }, { x: 108, y: 100, depth: 50 }]);
  assert.equal(pickPoint(view, 93, 100, 0), 0);
});

test('a highlighted point beats a dimmed one in front of it', () => {
  const view = viewOf([{ x: 100, y: 100, depth: 200 }, { x: 100, y: 100, depth: 50, alpha: DIM }]);
  assert.equal(pickPoint(view, 100, 100), 0);
});

test('among dimmed points the front-most wins', () => {
  const view = viewOf([{ x: 100, y: 100, depth: 200, alpha: DIM }, { x: 100, y: 100, depth: 50, alpha: DIM }]);
  assert.equal(pickPoint(view, 100, 100), 1);
});

test('a near miss picks the nearest highlighted centre within the slop', () => {
  const view = viewOf([{ x: 100, y: 100, radius: 5 }, { x: 130, y: 100, radius: 5 }]);
  assert.equal(pickPoint(view, 112, 100, 16), 0);
  assert.equal(pickPoint(view, 118, 100, 16), 1);
  assert.equal(pickPoint(view, 115, 100, 8), -1, 'both centres are beyond an 8 px slop');
});

test('a larger slop (touch) reaches further', () => {
  const view = viewOf([{ x: 100, y: 100, radius: 5 }]);
  assert.equal(pickPoint(view, 120, 100, 16), -1);
  assert.equal(pickPoint(view, 120, 100, 26), 0);
});

test('a dimmed point is not picked on a near miss', () => {
  const view = viewOf([{ x: 100, y: 100, radius: 5, alpha: DIM }]);
  assert.equal(pickPoint(view, 103, 100), 0, 'inside its disc it is still pickable');
  assert.equal(pickPoint(view, 110, 100), -1);
});

test('a direct hit beats a near miss on a nearer centre', () => {
  // The pointer is inside the big disc but closer to the small point's centre.
  const view = viewOf([{ x: 100, y: 100, radius: 30 }, { x: 134, y: 100, radius: 5 }]);
  assert.equal(pickPoint(view, 127, 100), 0);
});

test('points outside the view volume are ignored', () => {
  const view = viewOf([{ x: 100, y: 100, visible: false }]);
  assert.equal(pickPoint(view, 100, 100), -1);
});

test('tiny far-away points keep a minimum hit radius', () => {
  const view = viewOf([{ x: 100, y: 100, radius: 2.5 }]);
  assert.equal(pickPoint(view, 100 + minHitRadius, 100, 0), 0);
  assert.equal(pickPoint(view, 100 + minHitRadius + 0.5, 100, 0), -1);
});

test('the default slop is 16 px', () => {
  const view = viewOf([{ x: 100, y: 100, radius: 5 }]);
  assert.equal(pickPoint(view, 115, 100), 0);
  assert.equal(pickPoint(view, 117, 100), -1);
});

test('search matches stand out on a large map without merging when there are many', () => {
  const large = pointSizing(77_000, 1);
  assert.equal(matchSize(400, large), large.activeSize); // a few: as large as a selected point
  assert.ok(matchSize(20_000, large) < large.activeSize && matchSize(20_000, large) > large.size);
  assert.equal(matchSize(77_000, large), large.size); // everything matches: nothing changes
});

test('search matches keep their size on a small map', () => {
  const small = pointSizing(278, 1);
  assert.equal(matchSize(12, small), small.size);
});
