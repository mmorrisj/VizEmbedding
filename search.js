// Finds items by name. A pure function, imported by app.js.

/**
 * Indices of the names containing `query`, ignoring case: exact matches first, then names that start
 * with it, then the rest. Returns null for an empty query, which is not a search at all.
 */
export function findMatches(names, query) {
  const wanted = query.trim().toLowerCase();
  if (!wanted) return null;
  const exact = [];
  const starting = [];
  const containing = [];
  names.forEach((name, i) => {
    const lower = name.toLowerCase();
    const at = lower.indexOf(wanted);
    if (at < 0) return;
    if (at > 0) containing.push(i);
    else if (lower.length > wanted.length) starting.push(i);
    else exact.push(i);
  });
  return [...exact, ...starting, ...containing];
}
