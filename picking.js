// Works out how big points are drawn and which one is under the pointer. Pure functions with no
// three.js or DOM dependency, so they can be unit-tested with Node (tests/picking.test.js).
// build.py inlines this into the page.

export const MAX_POINT_PIXELS = 90; // largest drawn diameter, in device pixels (also used by the shader)
const FULL_SIZE_COUNT = 300; // maps up to this many points are drawn at full size
// How fast points shrink as the count grows. Chosen by eye on real and synthetic maps of 10,000 to
// 77,000 points: at 1/2, spread-out maps turn to specks; at 1/3, dense clusters hide a selection.
const SHRINK_EXPONENT = 0.4;
const MIN_POINT_CSS_PIXELS = 2; // smallest drawn diameter on any screen

/**
 * Point sizes for a map of `count` points, so that large maps do not merge into solid blobs.
 * `pixelRatio` is device pixels per CSS px.
 *   size          world-space diameter
 *   activeSize    the same for a selected or hovered point; shrinks more slowly so it stands out
 *   minPixels     smallest drawn diameter, in device pixels
 *   minHitRadius  smallest clickable radius, in CSS px
 */
export function pointSizing(count, pixelRatio) {
  const scale = Math.min(1, (FULL_SIZE_COUNT / count) ** SHRINK_EXPONENT);
  return {
    size: 2 * scale,
    activeSize: 3.2 * Math.sqrt(scale),
    minPixels: Math.max(MIN_POINT_CSS_PIXELS * pixelRatio, 5 * scale),
    minHitRadius: Math.max(2, 5 * scale),
  };
}

/** World size for `count` search matches: as on a map of only the matches, up to a selected point's size. */
export function matchSize(count, sizing) {
  return Math.min(pointSizing(count, 1).size, sizing.activeSize);
}

/** Radius of a point as drawn, in CSS px. Mirrors gl_PointSize in the vertex shader. */
export function drawnRadius(size, pointScale, depth, pixelRatio, minPixels) {
  const diameter = Math.min(MAX_POINT_PIXELS, Math.max(minPixels, size * pointScale / depth));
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
 *   minPixels, minHitRadius  from pointSizing()
 */
export function pickPoint(view, x, y, slop = 16) {
  const { screen, viewDepth, sizes, alphas, pointScale, pixelRatio, minPixels, minHitRadius } = view;
  let hit = -1;
  let hitDepth = Infinity;
  let hitHighlighted = false;
  let near = -1;
  let nearDistanceSq = slop * slop;
  for (let i = 0; i < viewDepth.length; i++) {
    if (screen[i * 3 + 2] < 0) continue;
    const distanceSq = (screen[i * 3] - x) ** 2 + (screen[i * 3 + 1] - y) ** 2;
    const highlighted = alphas[i] > 0.5;
    const radius = drawnRadius(sizes[i], pointScale, viewDepth[i], pixelRatio, minPixels);
    const hitRadius = Math.max(minHitRadius, radius);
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
