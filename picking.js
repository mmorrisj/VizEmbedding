// Works out which point is under the pointer. Pure functions with no three.js or DOM dependency,
// so they can be unit-tested with Node (tests/picking.test.js). build.py inlines this into the page.

export const MIN_POINT_PIXELS = 5; // drawn diameter limits, in device pixels (also used by the shader)
export const MAX_POINT_PIXELS = 90;
export const MIN_HIT_RADIUS = 5; // CSS px; far-away points are drawn tiny but stay this easy to hit

/** Radius of a point as drawn, in CSS px. Mirrors gl_PointSize in the vertex shader. */
export function drawnRadius(size, pointScale, depth, pixelRatio) {
  const diameter = Math.min(MAX_POINT_PIXELS, Math.max(MIN_POINT_PIXELS, size * pointScale / depth));
  return diameter / pixelRatio / 2;
}

/**
 * Index of the point the pointer at (x, y) is on, or -1.
 *
 * If the pointer is inside one or more drawn discs, the front-most wins, with highlighted points
 * beating dimmed ones because they are what shows through. Otherwise the nearest highlighted
 * point whose centre is within `slop` px wins, so a near miss still counts.
 *
 * `view` describes the points as currently drawn:
 *   screen      Float32Array, 3 per point: x, y in CSS px, then a value below 0 if not visible
 *   viewDepth   Float32Array, depth along the camera's view axis
 *   sizes       Float32Array, world-space size (the shader's aSize)
 *   alphas      Float32Array, opacity; above 0.5 counts as highlighted
 *   pointScale  number, the shader's size-to-device-pixels factor
 *   pixelRatio  number, device pixels per CSS px
 */
export function pickPoint(view, x, y, slop = 16) {
  const { screen, viewDepth, sizes, alphas, pointScale, pixelRatio } = view;
  let hit = -1;
  let hitDepth = Infinity;
  let hitHighlighted = false;
  let near = -1;
  let nearDistanceSq = slop * slop;
  for (let i = 0; i < viewDepth.length; i++) {
    if (screen[i * 3 + 2] < 0) continue;
    const distanceSq = (screen[i * 3] - x) ** 2 + (screen[i * 3 + 1] - y) ** 2;
    const highlighted = alphas[i] > 0.5;
    const hitRadius = Math.max(MIN_HIT_RADIUS, drawnRadius(sizes[i], pointScale, viewDepth[i], pixelRatio));
    if (distanceSq <= hitRadius * hitRadius) {
      const better = highlighted === hitHighlighted ? viewDepth[i] < hitDepth : highlighted;
      if (better) {
        hit = i;
        hitDepth = viewDepth[i];
        hitHighlighted = highlighted;
      }
    } else if (highlighted && distanceSq < nearDistanceSq) {
      near = i;
      nearDistanceSq = distanceSq;
    }
  }
  return hit >= 0 ? hit : near;
}
