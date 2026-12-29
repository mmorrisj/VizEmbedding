// Works out how far away the camera must be. A pure function, imported by app.js and tested by
// tests/view.test.js.

/**
 * Distance at which a ball just fits a free area of the screen, for a camera looking at its centre.
 * `height` is the whole view's height in the same px, which `halfFovTan`, the tangent of half the
 * vertical field of view, applies to.
 */
export function distanceToFit(radius, freeWidth, freeHeight, height, halfFovTan) {
  const halfAngle = Math.atan(halfFovTan * Math.min(freeWidth, freeHeight) / height);
  return radius / Math.sin(halfAngle);
}
