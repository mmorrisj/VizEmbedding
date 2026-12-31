// Fits label text on the screen. A pure function, imported by app.js and tested by
// tests/labels.test.js.

export const MAX_LABEL = 40; // characters of an ordinary label
const MIN_SHORTENED = 12; // a name cut shorter than this says too little to show

const measure = (text, widthOf) => {
  let total = 0;
  for (let i = 0; i < text.length; i++) total += widthOf(text[i]);
  return total;
};

/** `text`, cut to at most `limit` characters and `room` px, with an ellipsis if anything is missing. */
function shorten(text, room, limit, widthOf) {
  if (text.length <= limit && measure(text, widthOf) <= room) return text;
  let width = widthOf('…');
  let length = 0;
  while (length < Math.min(text.length, limit - 1) && (width += widthOf(text[length])) <= room) length++;
  return `${text.slice(0, length).trimEnd()}…`;
}

/**
 * The text and left edge of a label that starts at `x`, or null if there is no room for it.
 * `widthOf` gives a letter's width, and `left` and `right` bound the free part of the screen, in px.
 * A label to `keep` stays as whole as the screen allows, and moves left if it has to.
 */
export function fitLabel(text, x, widthOf, left, right, keep) {
  if (keep) {
    const kept = shorten(text, right - left, Infinity, widthOf);
    return { text: kept, x: Math.min(x, right - measure(kept, widthOf)) };
  }
  const short = shorten(text, right - x, MAX_LABEL, widthOf);
  return short !== text && short.length < MIN_SHORTENED ? null : { text: short, x };
}
