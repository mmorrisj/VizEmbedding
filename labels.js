// Fits label text on the screen. A pure function, imported by app.js and tested by
// tests/labels.test.js.

export const MAX_LABEL = 40; // characters of an ordinary label
const MIN_SHORTENED = 12; // a name cut shorter than this says too little to show

const shorten = (text, length) => (text.length <= length ? text : `${text.slice(0, length - 1).trimEnd()}…`);

/**
 * The text and left edge of a label that starts at `x`, or null if there is no room for it.
 * `left` and `right` bound the free part of the screen in px. A label to `keep` stays as whole as
 * the screen allows, and moves left if it has to.
 */
export function fitLabel(text, x, charWidth, left, right, keep) {
  if (keep) {
    const kept = shorten(text, Math.floor((right - left) / charWidth));
    return { text: kept, x: Math.min(x, right - kept.length * charWidth) };
  }
  const length = Math.min(MAX_LABEL, Math.floor((right - x) / charWidth));
  if (text.length > length && length < MIN_SHORTENED) return null;
  return { text: shorten(text, length), x };
}
