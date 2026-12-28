// Links to a view of the map, kept in the page address after "#", for example "#item=bat&view=raw" or
// "#search=something+to+eat&by=meaning". Pure functions, imported by app.js.

/**
 * The address fragment for a view; empty for the starting one. A view has the selected item's index
 * (or -1), the layout, the search text, and byMeaning: whether that is a search by meaning.
 */
export function linkTo(words, { index, layout, search, byMeaning }) {
  const link = new URLSearchParams();
  if (index >= 0) {
    // By name, not number, so that links survive a rebuilt map. Names can repeat; "copy" says which.
    link.set('item', words[index]);
    let copy = 1;
    for (let i = 0; i < index; i++) if (words[i] === words[index]) copy++;
    if (copy > 1) link.set('copy', copy);
  }
  if (search.trim()) {
    link.set('search', search.trim());
    if (byMeaning) link.set('by', 'meaning');
  }
  if (layout === 'pca') link.set('view', 'raw');
  return link.toString() && `#${link}`;
}

/** Read a fragment back into a view, plus missing: whether its item is not on this map. */
export function readLink(hash, words) {
  const link = new URLSearchParams(hash.replace(/^#/, ''));
  const search = (link.get('search') ?? '').trim();
  const view = {
    index: -1,
    layout: link.get('view') === 'raw' ? 'pca' : 'tsne',
    search,
    byMeaning: search !== '' && link.get('by') === 'meaning',
    missing: false,
  };
  if (!link.has('item')) return view;
  const name = link.get('item');
  let index = words.indexOf(name);
  for (let copy = Number(link.get('copy') ?? 1); index >= 0 && copy !== 1; copy--) {
    index = copy > 1 ? words.indexOf(name, index + 1) : -1;
  }
  return { ...view, index, missing: index < 0 };
}
