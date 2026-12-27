// Links to a view of the map, kept in the page address after "#", for example "#item=bat&view=raw".
// Pure functions, imported by app.js.

/** The address fragment for a selected item (or -1) and layout; empty for the starting view. */
export function linkTo(words, index, layout) {
  const link = new URLSearchParams();
  if (index >= 0) {
    // By name, not number, so that links survive a rebuilt map. Names can repeat; "copy" says which.
    link.set('item', words[index]);
    let copy = 1;
    for (let i = 0; i < index; i++) if (words[i] === words[index]) copy++;
    if (copy > 1) link.set('copy', copy);
  }
  if (layout === 'pca') link.set('view', 'raw');
  return link.toString() && `#${link}`;
}

/** Read a fragment back: {index, layout, missing}, where missing means its item is not on this map. */
export function readLink(hash, words) {
  const link = new URLSearchParams(hash.replace(/^#/, ''));
  const layout = link.get('view') === 'raw' ? 'pca' : 'tsne';
  if (!link.has('item')) return { index: -1, layout, missing: false };
  const name = link.get('item');
  let index = words.indexOf(name);
  for (let copy = Number(link.get('copy') ?? 1); index >= 0 && copy !== 1; copy--) {
    index = copy > 1 ? words.indexOf(name, index + 1) : -1;
  }
  return { index, layout, missing: index < 0 };
}
