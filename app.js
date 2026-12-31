/* global EMBEDDING_DATA, PAGE */
// Interactive 3D map of word embeddings.
// build.py inlines this file into template.html. The data is either inlined with it as JSON
// (embedding-map.html) or fetched as binary files from beside the page (build.py --split).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { SIMILARITY_SCALE, datasetFromJson, fetchDataset } from './dataset.js';
import { fitLabel } from './labels.js';
import { linkTo, readLink } from './link.js';
import { distanceToFit } from './view.js';
import { closestItems, loadEmbedder, MODEL_MEGABYTES } from './meaning.js';
import { MAX_POINT_PIXELS, matchSize, pickPoint, pointSizing } from './picking.js';
import { findMatches } from './search.js';

const $ = (selector) => document.querySelector(selector);

async function loadData() {
  if (!EMBEDDING_DATA.manifest) return datasetFromJson(EMBEDDING_DATA);
  $('#sub').textContent = 'Loading the map…';
  try {
    return await fetchDataset(EMBEDDING_DATA.manifest);
  } catch (error) {
    $('#sub').textContent = `The map's data could not be loaded. ${error.message}`;
    throw error;
  }
}
const data = await loadData();
const COUNT = data.count;
const NEIGHBOR_COUNT = data.neighborCount;
/** Indices of word i's nearest neighbours, nearest first. A view, not a copy. */
const neighborsOf = (i) => data.neighborIndex.subarray(i * NEIGHBOR_COUNT, (i + 1) * NEIGHBOR_COUNT);

// ---------------------------------------------------------------- constants

const BACKGROUND = '#191919';
const PALETTE = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];
const MIXED_COLOR = '#c9c9c9';

const FOV_DEGREES = 50;
const HALF_FOV_TAN = Math.tan(Math.PI * (FOV_DEGREES / 2) / 180);
const HOME_CAMERA = new THREE.Vector3(60, 40, 105); // further out on screens too small for the map
const MAP_RADIUS = 50; // LAYOUT_RADIUS in embed.py: 95% of the points are within it
const FLY_DISTANCE = 48; // camera distance from a word after flying to it
const FLY_MS = 900;
const MORPH_MS = 1100;

const PIXEL_RATIO = Math.min(devicePixelRatio, 2);
const POINT = pointSizing(COUNT, PIXEL_RATIO);
const DIM_ALPHA = 0.13;

const NARROW_SCREEN = 640; // px; below this the panel docks to the bottom
const PANEL_SPACE = 302; // px the panel takes on the left of a wide screen
const PANEL_SHARE = 0.42; // of a narrow screen's height, as in template.html
const MAX_WORD_LABELS = 70;
const MAX_WORD_LABELS_FOCUSED = 60;
const MAX_LISTED_MATCHES = 8; // search matches listed under the box; the map highlights them all
const ADDRESS_PAUSE_MS = 400; // the same for the page address, which browsers limit how often a page may change
const SEARCH_PAUSE_MS = 150; // how long typing must pause before a search by meaning
const LONG_NAME = 30; // characters; the panel is laid out for titles if any name is longer
const MAX_LISTED = 5000; // buttons in the "All … as a list" section, shared equally between groups

const DESCRIPTION = `Position comes from an AI model; color is a ${data.autoGroups ? 'group found automatically' : 'category assigned by hand'}.`;
const LAYOUT_NOTES = {
  tsne: `Arranged by ${data.method === 'umap' ? 'UMAP' : 't-SNE'} so close ${PAGE.items} stay close. Keeps ${Math.round(data.kept.tsne * 100)}% of each ${PAGE.item}'s true nearest neighbors. Distances between far-apart clusters mean little.`,
  pca: `A direct projection (PCA): ${data.dims} dimensions cast onto 3. Keeps ${Math.round(data.kept.pca * 100)}% of true nearest neighbors, so it looks messier.`,
};

// Group colours come from the data when given; otherwise from the palette, then generated hues.
// Mixed groups (members share no meaning) are grey and get no cluster label.
const mixed = data.mixed;
let paletteIndex = 0;
const groupColors = data.groups.map((_, g) => {
  if (data.colors[g]) return data.colors[g];
  if (mixed[g]) return MIXED_COLOR;
  const c = paletteIndex++;
  return PALETTE[c] ?? `hsl(${Math.round(c * 137.508 + 20) % 360},62%,58%)`;
});

// -------------------------------------------------------------------- state

let layout = 'tsne';
let selected = -1; // word index, or -1
let hovered = -1; // word index, or -1
let focusGroup = -1; // group index isolated via the legend, or -1
let matches = null; // indices of the items the search found, or null when not searching
let morph = null; // {start, from, to} while points move between layouts
let viewScale = 1; // how much further out the camera is than on a wide screen
let flight = null; // {start, targetFrom, targetTo, cameraFrom, cameraTo} while the camera flies
let needsFrame = true; // set whenever something visible changed; the loop skips idle frames
let width = 0;
let height = 0;

// -------------------------------------------------------------------- scene

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(PIXEL_RATIO);
document.body.prepend(renderer.domElement);
const canvas = renderer.domElement;

const scene = new THREE.Scene();
scene.background = new THREE.Color(BACKGROUND);

const camera = new THREE.PerspectiveCamera(FOV_DEGREES, 1, 0.1, 1000);
camera.position.copy(HOME_CAMERA);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.minDistance = 6;
controls.maxDistance = 260;
controls.autoRotateSpeed = 0.5;
controls.autoRotate = !matchMedia('(prefers-reduced-motion: reduce)').matches;
controls.addEventListener('start', () => {
  controls.autoRotate = false;
  flight = null;
});
controls.addEventListener('change', () => {
  needsFrame = true;
});

// ------------------------------------------------------------------- points

const positions = data.layouts.tsne.slice(); // a copy: it is animated when the layout changes
const colors = new Float32Array(COUNT * 3);
const sizes = new Float32Array(COUNT);
const alphas = new Float32Array(COUNT).fill(1);
// The shader below skips three.js's output colour conversion, so store sRGB values directly.
data.group.forEach((g, i) => new THREE.Color(groupColors[g]).convertLinearToSRGB().toArray(colors, i * 3));

const pointGeometry = new THREE.BufferGeometry();
pointGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
pointGeometry.setAttribute('aCol', new THREE.BufferAttribute(colors, 3));
pointGeometry.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
pointGeometry.setAttribute('aAlpha', new THREE.BufferAttribute(alphas, 1));

const POINT_VERTEX_SHADER = `
attribute vec3 aCol;
attribute float aSize, aAlpha;
uniform float h, dim;
varying vec3 c;
varying float a;
void main() {
  c = aCol;
  a = aAlpha;
  vec4 m = modelViewMatrix * vec4(position, 1.);
  gl_Position = projectionMatrix * m;
  gl_PointSize = clamp(aSize * h / -m.z, ${POINT.minPixels.toFixed(3)}, ${MAX_POINT_PIXELS}.);
  // Each pass draws only its own points; move the others outside the clip volume.
  if ((aAlpha < .5) != (dim > .5)) gl_Position = vec4(2., 2., 2., 1.);
}`;

// Draws each point as a lit sphere: a disc with a fake normal and one light.
const POINT_FRAGMENT_SHADER = `
varying vec3 c;
varying float a;
void main() {
  vec2 p = gl_PointCoord * 2. - 1.;
  float r = length(p);
  if (r > 1.) discard;
  vec3 normal = normalize(vec3(p.x, -p.y, sqrt(1. - r * r)));
  float lit = .72 + .4 * max(0., dot(normal, normalize(vec3(-.4, .6, .8))));
  gl_FragColor = vec4(c * lit, a * smoothstep(1., .96, r));
}`;

// Two passes over the same geometry: highlighted points write depth, dimmed points are drawn
// afterwards without writing it, so a dimmed point in front cannot hide a highlighted one behind.
const pointScale = { value: 1 }; // shared uniform: converts world size to pixels
for (const dim of [false, true]) {
  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: !dim,
    uniforms: { h: pointScale, dim: { value: dim ? 1 : 0 } },
    vertexShader: POINT_VERTEX_SHADER,
    fragmentShader: POINT_FRAGMENT_SHADER,
  });
  const points = new THREE.Points(pointGeometry, material);
  points.frustumCulled = false;
  points.renderOrder = dim ? 1 : 0;
  scene.add(points);
}

// Lines from the selected word to each of its nearest neighbours.
const lineGeometry = new THREE.BufferGeometry();
lineGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(NEIGHBOR_COUNT * 6), 3));
const neighborLines = new THREE.LineSegments(
  lineGeometry,
  new THREE.LineBasicMaterial({ color: '#bdbdbd', transparent: true, opacity: 0.6 }),
);
neighborLines.frustumCulled = false;
neighborLines.visible = false;
scene.add(neighborLines);

function updateNeighborLines() {
  const attribute = lineGeometry.attributes.position;
  neighborsOf(selected).forEach((j, k) => {
    attribute.array.set(positions.subarray(selected * 3, selected * 3 + 3), k * 6);
    attribute.array.set(positions.subarray(j * 3, j * 3 + 3), k * 6 + 3);
  });
  attribute.needsUpdate = true;
}

/** Recompute each point's size and opacity from the current selection, search, focus and hover. */
function updatePointStyles() {
  let highlighted = null;
  if (selected >= 0) highlighted = new Set([selected, ...neighborsOf(selected)]);
  else if (matches?.length) highlighted = new Set(matches);
  const isSearch = selected < 0 && matches?.length > 0;
  const highlightedSize = isSearch ? matchSize(matches.length, POINT) : POINT.size;
  for (let i = 0; i < COUNT; i++) {
    const on = highlighted ? highlighted.has(i) : focusGroup < 0 || data.group[i] === focusGroup;
    alphas[i] = on ? 1 : DIM_ALPHA;
    sizes[i] = i === selected || i === hovered ? POINT.activeSize : on ? highlightedSize : POINT.size;
  }
  pointGeometry.attributes.aAlpha.needsUpdate = true;
  pointGeometry.attributes.aSize.needsUpdate = true;
  needsFrame = true;
}

// ----------------------------------------------------------- camera motion

const easeInOutCubic = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (2 - 2 * t) ** 3 / 2);

function flyTo(wordIndex) {
  const target = new THREE.Vector3().fromArray(data.layouts[layout], wordIndex * 3);
  const offset = camera.position.clone().sub(controls.target).normalize().multiplyScalar(FLY_DISTANCE * viewScale);
  flight = {
    start: performance.now(),
    targetFrom: controls.target.clone(),
    targetTo: target,
    cameraFrom: camera.position.clone(),
    cameraTo: target.clone().add(offset),
  };
}

function flyHome() {
  flight = {
    start: performance.now(),
    targetFrom: controls.target.clone(),
    targetTo: new THREE.Vector3(),
    cameraFrom: camera.position.clone(),
    cameraTo: HOME_CAMERA.clone().multiplyScalar(viewScale),
  };
}

// ---------------------------------------------------------------- side panel

function element(tag, properties = {}, children = []) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

$('#panel').classList.toggle('long', data.words.some((name) => name.length > LONG_NAME));
$('#sub').textContent = `${COUNT} ${PAGE.items} placed by meaning. ${PAGE.description || DESCRIPTION}`;

const legendButtons = data.groups.map((name, g) => {
  const swatch = element('i');
  swatch.style.background = groupColors[g];
  const button = element('button', {}, [swatch, name]);
  button.onclick = () => {
    const next = focusGroup === g ? -1 : g;
    select(-1);
    clearSearch();
    focusGroup = next;
    updateLegend();
    updatePointStyles();
  };
  return button;
});
$('#legend').append(...legendButtons);

function updateLegend() {
  $('#legend').className = focusGroup < 0 ? '' : 'f';
  legendButtons.forEach((button, g) => button.setAttribute('aria-pressed', focusGroup === g));
}

/** Keep the page address linking to what is shown. Replaces it, so clicking around does not fill up Back. */
function updateAddress() {
  clearTimeout(addressTimer);
  const byMeaning = meaningBox.checked || meaningOffered;
  const link = linkTo(data.words, { index: selected, layout, search: searchBox.value, byMeaning });
  history.replaceState(null, '', link || location.pathname + location.search);
}

/** Show what the page address links to. */
function followAddress() {
  const link = readLink(location.hash, data.words);
  setLayout(link.layout);
  // A link must not start the model's download, so unless it is loaded, only offer a search by meaning.
  const byMeaning = link.byMeaning && data.loadVectors !== null;
  meaningBox.checked = byMeaning && meaningRequest !== null;
  searchBox.value = link.search;
  updateSearch(byMeaning && !meaningBox.checked);
  select(link.index);
  if (!link.missing) return;
  searchBox.setCustomValidity(`The linked ${PAGE.item} is not on this map`);
  searchBox.reportValidity();
}
addEventListener('hashchange', followAddress); // a link pasted into, or edited in, an open page

let detailsRequest = null; // the promise of all items' details, once the first item is opened

/** Fill `list` with an item's details. Split builds fetch them the first time, so this may finish later. */
async function showDetails(wordIndex, list) {
  try {
    detailsRequest ??= data.loadDetails();
    const { columns, rows } = await detailsRequest;
    columns.forEach((name, c) => {
      const text = rows[wordIndex][c];
      if (!text) return;
      // Only whole web addresses become links, so data cannot smuggle in a javascript: one.
      const isLink = /^https?:\/\/\S+$/i.test(text);
      const value = isLink ? element('a', { href: text, textContent: text, target: '_blank', rel: 'noopener noreferrer' }) : text;
      list.append(element('dt', { textContent: name }), element('dd', {}, [value]));
    });
  } catch (error) {
    detailsRequest = null; // try again next time
    list.append(element('dd', { textContent: `The details could not be loaded. ${error.message}` }));
  }
}

/** Select a word (or clear the selection with -1), show its neighbours and fly to it. */
function select(wordIndex) {
  selected = wordIndex;
  if (wordIndex >= 0) {
    focusGroup = -1;
    controls.autoRotate = false;
  }
  updateAddress();
  updateLegend();
  updatePointStyles();
  neighborLines.visible = wordIndex >= 0;

  const panel = $('#sel');
  panel.hidden = wordIndex < 0;
  panel.replaceChildren();
  if (wordIndex < 0) return;

  const clear = element('button', { textContent: 'Clear' });
  clear.onclick = () => {
    select(-1);
    flyHome();
  };
  panel.append(
    element('div', { className: 'top' }, [element('h2', { textContent: data.words[wordIndex] }), clear]),
    element('p', { className: 'note', textContent: `Closest in meaning, measured in all ${data.dims} dimensions` }),
  );
  if (data.loadDetails) {
    const list = element('dl');
    panel.querySelector('.top').after(list);
    showDetails(wordIndex, list);
  }
  neighborsOf(wordIndex).forEach((j, k) => {
    const similarity = data.neighborSimilarity[wordIndex * NEIGHBOR_COUNT + k] / SIMILARITY_SCALE;
    const fill = element('i');
    fill.style.width = `${Math.max(0, similarity * 100)}%`;
    const row = element('button', { className: 'nb', title: data.words[j] }, [
      element('span', { textContent: data.words[j] }),
      element('b', {}, [fill]),
      element('em', { textContent: similarity.toFixed(2) }),
    ]);
    row.onclick = () => select(j);
    panel.append(row);
  });
  flyTo(wordIndex);
  panel.scrollIntoView({ block: 'nearest' });
}

function setLayout(next) {
  if (next === layout) return;
  layout = next;
  morph = { start: performance.now(), from: positions.slice(), to: data.layouts[next] };
  document.querySelectorAll('.seg button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.l === next));
  $('#lnote').textContent = LAYOUT_NOTES[next];
  updateAddress();
  if (selected >= 0) flyTo(selected);
}
document.querySelectorAll('.seg button').forEach((b) => {
  b.onclick = () => setLayout(b.dataset.l);
});
$('#lnote').textContent = LAYOUT_NOTES.tsne;

// Search: typing highlights every match on the map and lists the first few.
const searchBox = $('#q');
const meaningBox = $('#meaning');
let meaningRequest = null; // the promise of [embed, vectors], once turned on
let meaningTimer = 0;
let meaningTurn = 0; // counts changes to the search, so late results can be dropped
let meaningOffered = false; // whether a link asks for a search by meaning that is not turned on yet
let addressTimer = 0;

/**
 * Highlight the matches for the typed text, or stop searching if there is none. With offerMeaning,
 * explain how to search by meaning for it instead.
 */
function updateSearch(offerMeaning = false) {
  searchBox.setCustomValidity('');
  meaningOffered = offerMeaning;
  clearTimeout(addressTimer);
  addressTimer = setTimeout(updateAddress, ADDRESS_PAUSE_MS);
  clearTimeout(meaningTimer);
  meaningTurn++;
  const byMeaning = meaningBox.checked && searchBox.value.trim() !== '';
  // A search by meaning finishes later; until then the previous matches stay.
  if (byMeaning) meaningTimer = setTimeout(searchByMeaning, SEARCH_PAUSE_MS);
  else matches = offerMeaning ? null : findMatches(data.words, searchBox.value);
  focusGroup = -1;
  if (selected >= 0) {
    select(-1);
    flyHome(); // the matches may be anywhere, not just around the last selection
  }
  updateLegend();
  updatePointStyles();
  if (byMeaning) return;
  if (offerMeaning) {
    listMatches(`This link looks for ${PAGE.items} close in meaning to “${searchBox.value}”. Tick “Search by meaning” to see them.`);
    return;
  }
  if (!matches) {
    $('#found').hidden = true;
    return;
  }
  const count = matches.length === 1 ? `1 ${PAGE.item} contains` : `${matches.length || 'No'} ${PAGE.items} contain`;
  const listed = matches.length > MAX_LISTED_MATCHES ? ` The first ${MAX_LISTED_MATCHES}:` : '';
  listMatches(`${count} “${searchBox.value.trim()}”.${listed}`);
}

/** List the first matches under the search box, below a message. */
function listMatches(message) {
  $('#found').hidden = false;
  $('#count').textContent = message;
  $('#matches').replaceChildren(...(matches ?? []).slice(0, MAX_LISTED_MATCHES).map((i) => {
    const button = element('button', { title: data.words[i] }, [element('span', { textContent: data.words[i] })]);
    button.onclick = () => select(i);
    return button;
  }));
}

// Search by meaning: offered only when the map has vectors. Nothing is downloaded until it is turned on.
/** Load the model and the items' vectors, once, showing progress beside the checkbox. */
async function loadMeaning() {
  const note = $('#meaning-note');
  try {
    meaningRequest ??= Promise.all([
      loadEmbedder((bytes) => { note.textContent = `Loading the search model… ${Math.round(bytes / 1e6)} MB`; }),
      data.loadVectors(),
    ]);
    const loaded = await meaningRequest;
    note.textContent = 'Search by meaning';
    return loaded;
  } catch (error) {
    meaningRequest = null; // try again next time
    note.textContent = `Search by meaning could not be loaded. ${error.message}`;
    return null;
  }
}

async function searchByMeaning() {
  const turn = meaningTurn;
  const query = searchBox.value.trim();
  const loaded = await loadMeaning();
  if (!loaded) return;
  const [embed, vectors] = loaded;
  const wanted = await embed(query);
  if (turn !== meaningTurn) return; // the text changed meanwhile
  matches = closestItems(wanted, vectors, MAX_LISTED_MATCHES).map((item) => item.index);
  updatePointStyles();
  listMatches(`Closest in meaning to “${query}”:`);
}

$('#meaning-option').hidden = !data.loadVectors;
const searchMegabytes = Math.round(MODEL_MEGABYTES + (data.words.length * data.dims) / 1e6); // a byte per value
$('#meaning-note').textContent = `Search by meaning (downloads about ${searchMegabytes} MB)`;
meaningBox.addEventListener('change', () => {
  if (meaningBox.checked) loadMeaning();
  matches = null; // those of the other kind of search
  $('#found').hidden = true;
  updateSearch();
});

function clearSearch() {
  searchBox.value = '';
  updateSearch();
}

searchBox.addEventListener('input', () => updateSearch());
searchBox.addEventListener('keydown', (event) => {
  if (event.key !== 'Enter' || !matches || meaningBox.checked) return;
  // Enter goes to an item only when it is clear which one is meant; otherwise all stay highlighted.
  const isExact = matches.length > 0 && data.words[matches[0]].toLowerCase() === searchBox.value.trim().toLowerCase();
  if (isExact || matches.length === 1) select(matches[0]);
  searchBox.setCustomValidity(matches.length ? '' : `That ${PAGE.item} is not on this map`);
  searchBox.reportValidity();
});

// The "All … as a list" section: a keyboard-friendly alternative to clicking points.
// Large maps list only the first items of each group, because every item is a page element.
const listedPerGroup = COUNT > MAX_LISTED ? Math.ceil(MAX_LISTED / data.groups.length) : COUNT;
const members = data.groups.map(() => []);
data.group.forEach((g, i) => members[g].push(i));
data.groups.forEach((name, g) => {
  $('#all').append(element('h3', { textContent: name }));
  for (const i of members[g].slice(0, listedPerGroup)) {
    const button = element('button', { textContent: data.words[i] });
    button.onclick = () => select(i);
    $('#all').append(button);
  }
  const unlisted = members[g].length - listedPerGroup;
  if (unlisted > 0) $('#all').append(element('p', { textContent: `${unlisted} more not listed. Use search to find them.` }));
});

// ----------------------------------------------------- projection & picking

// Per point: screen x, screen y, and distance from the camera (-1 when outside the view volume).
const screen = new Float32Array(COUNT * 3);
// Per point: depth along the camera's view axis, which is what sizes and depth-sorts the drawn discs.
const viewDepth = new Float32Array(COUNT);
const scratch = new THREE.Vector3();

function projectPoints() {
  for (let i = 0; i < COUNT; i++) {
    scratch.fromArray(positions, i * 3);
    const distance = camera.position.distanceTo(scratch);
    scratch.applyMatrix4(camera.matrixWorldInverse);
    viewDepth[i] = -scratch.z;
    scratch.applyMatrix4(camera.projectionMatrix);
    screen[i * 3] = (scratch.x + 1) * width / 2;
    screen[i * 3 + 1] = (1 - scratch.y) * height / 2;
    screen[i * 3 + 2] = scratch.z < 1 && scratch.z > -1 ? distance : -1;
  }
}

// What pickPoint needs to know about the points as drawn. The arrays are shared, not copied;
// resize() keeps the two numbers current.
const pickView = {
  screen, viewDepth, sizes, alphas, pointScale: 1, pixelRatio: 1, minPixels: POINT.minPixels, minHitRadius: POINT.minHitRadius,
};
const pick = (x, y, slop) => pickPoint(pickView, x, y, slop);

let pointerDownAt = null;
canvas.addEventListener('pointermove', (event) => {
  if (event.buttons) return; // dragging
  const hit = pick(event.clientX, event.clientY);
  if (hit === hovered) return;
  hovered = hit;
  canvas.style.cursor = hit < 0 ? 'grab' : 'pointer';
  updatePointStyles();
});
canvas.addEventListener('pointerleave', () => {
  hovered = -1;
  updatePointStyles();
});
canvas.addEventListener('pointerdown', (event) => {
  pointerDownAt = [event.clientX, event.clientY];
});
canvas.addEventListener('pointerup', (event) => {
  // A click is a press and release without dragging.
  if (!pointerDownAt || Math.hypot(event.clientX - pointerDownAt[0], event.clientY - pointerDownAt[1]) >= 5) return;
  select(pick(event.clientX, event.clientY, event.pointerType === 'touch' ? 26 : 16));
});
addEventListener('keydown', (event) => {
  if (event.key !== 'Escape') return;
  // With an item open from a search, the first Escape goes back to the matches.
  if (selected < 0) clearSearch();
  select(-1);
  flyHome();
});

// ------------------------------------------------------------------- labels
// Labels are DOM spans positioned over the canvas. Each frame we place the most important ones
// first and skip any that would overlap an earlier label or the side panel.

const LABEL_STYLES = {
  g: { charWidth: 9, height: 22 }, // group name
  s: { charWidth: 8.5, height: 17 }, // selected or hovered word
  w: { charWidth: 7, height: 17 }, // ordinary word
};
const LABEL_MARGIN = 8; // px kept free at the screen's edge
const labelLayer = $('#labels');
/** A function giving the width in px of a letter in one kind of label. System fonts differ a lot. */
function letterWidths(kind) {
  const sample = labelLayer.appendChild(document.createElement('span'));
  sample.className = kind;
  const pen = document.createElement('canvas').getContext('2d');
  pen.font = getComputedStyle(sample).font;
  sample.remove();
  const widths = new Map();
  return (letter) => {
    if (!widths.has(letter)) widths.set(letter, pen.measureText(letter).width);
    return widths.get(letter);
  };
}
const letterWidth = { s: letterWidths('s'), w: letterWidths('w') };
const labelPool = []; // spans, reused between frames
const placedRects = []; // [left, top, right, bottom] of labels placed this frame
const labelOrder = new Uint32Array(COUNT); // scratch: candidate word indices, sorted by distance
let labelsUsed = 0;
let panelRect = $('#panel').getBoundingClientRect();
new ResizeObserver(() => {
  panelRect = $('#panel').getBoundingClientRect();
  needsFrame = true;
}).observe($('#panel'));

const overlaps = (a, b) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];

function placeLabel(text, kind, x, y, force = false) {
  const { charWidth, height: labelHeight } = LABEL_STYLES[kind];
  const rect = [x, y - labelHeight / 2, x + text.length * charWidth, y + labelHeight / 2];
  if (rect[0] > width || rect[2] < 0 || rect[1] > height || rect[3] < 0) return;
  if (!force) {
    const panel = [panelRect.left, panelRect.top, panelRect.right, panelRect.bottom];
    if (placedRects.some((other) => overlaps(rect, other)) || overlaps(rect, panel)) return;
  }
  placedRects.push(rect);
  const span = (labelPool[labelsUsed] ??= labelLayer.appendChild(document.createElement('span')));
  labelsUsed++;
  if (span.textContent !== text) span.textContent = text;
  span.className = kind;
  span.style.display = '';
  span.style.transform = `translate(${x}px,${y}px) translateY(-50%)`;
}

function placeWordLabel(i, kind, force = false) {
  const distance = screen[i * 3 + 2];
  if (distance <= 0) return;
  // Start the text just right of the point's drawn radius.
  const radius = Math.min(45, Math.max(2.5, sizes[i] * height / (4 * HALF_FOV_TAN) / distance));
  const x = screen[i * 3] + 5 + radius;
  if (x > width) return;
  const left = width <= NARROW_SCREEN ? LABEL_MARGIN : panelRect.right + LABEL_MARGIN;
  const label = fitLabel(data.words[i], x, letterWidth[kind], left, width - LABEL_MARGIN, force);
  if (!label) return;
  // A label that had to move left would cover its point, so it goes just below.
  const y = screen[i * 3 + 1] + (label.x < x ? radius + LABEL_STYLES[kind].height / 2 + 2 : 0);
  placeLabel(label.text, kind, label.x, y, force);
}

/** The median position of each group's words, per layout: where its name is drawn. */
function groupCentroids(coordinates) {
  return data.groups.map((_, g) => {
    const members = [];
    for (let i = 0; i < COUNT; i++) if (data.group[i] === g) members.push(i);
    const median = (axis) => members.map((i) => coordinates[i * 3 + axis]).sort((a, b) => a - b)[members.length >> 1];
    return new THREE.Vector3(median(0), median(1), median(2));
  });
}
const centroids = { tsne: groupCentroids(data.layouts.tsne), pca: groupCentroids(data.layouts.pca) };

function placeGroupLabels() {
  if (morph) return; // centroids are only valid once the points have settled
  for (let g = 0; g < data.groups.length; g++) {
    if (mixed[g]) continue;
    scratch.copy(centroids[layout][g]).project(camera);
    if (!(scratch.z < 1 && scratch.z > -1)) continue;
    const name = data.groups[g];
    placeLabel(name, 'g', (scratch.x + 1) * width / 2 - name.length * 4.5, (1 - scratch.y) * height / 2);
  }
}

function placeNearestWordLabels() {
  let candidates = 0;
  for (let i = 0; i < COUNT; i++) {
    if (screen[i * 3 + 2] > 0 && alphas[i] > 0.5 && i !== hovered) labelOrder[candidates++] = i;
  }
  const nearestFirst = labelOrder.subarray(0, candidates).sort((a, b) => screen[a * 3 + 2] - screen[b * 3 + 2]);
  const limit = Math.min(candidates, focusGroup < 0 ? MAX_WORD_LABELS : MAX_WORD_LABELS_FOCUSED);
  for (let n = 0; n < limit; n++) placeWordLabel(nearestFirst[n], 'w');
}

function updateLabels() {
  placedRects.length = 0;
  labelsUsed = 0;
  if (hovered >= 0) placeWordLabel(hovered, 's', true);
  if (selected >= 0 && selected !== hovered) placeWordLabel(selected, 's', true);
  if (selected >= 0) {
    for (const j of neighborsOf(selected)) if (j !== hovered) placeWordLabel(j, 'w');
  } else {
    if (focusGroup < 0 && !matches?.length) placeGroupLabels();
    placeNearestWordLabels();
  }
  for (let n = labelsUsed; n < labelPool.length; n++) labelPool[n].style.display = 'none';
}

// --------------------------------------------------------- resize and loop

function resize() {
  width = innerWidth;
  height = innerHeight;
  renderer.setSize(width, height);
  camera.aspect = width / height;
  // Shift the view so the scene is centred in the space the panel leaves free.
  if (width > NARROW_SCREEN) camera.setViewOffset(width, height, -PANEL_SPACE / 2, 0, width, height);
  else camera.setViewOffset(width, height, 0, height * 0.2, width, height);
  // Keep the map in view on a narrow screen, and when a phone is turned, without undoing any zooming.
  const isNarrow = width <= NARROW_SCREEN;
  const fit = distanceToFit(MAP_RADIUS, isNarrow ? width : width - PANEL_SPACE,
    isNarrow ? height * (1 - PANEL_SHARE) : height, height, HALF_FOV_TAN);
  const nextScale = Math.max(1, fit / HOME_CAMERA.length());
  camera.position.sub(controls.target).multiplyScalar(nextScale / viewScale).add(controls.target);
  viewScale = nextScale;
  pointScale.value = height * renderer.getPixelRatio() / (2 * HALF_FOV_TAN);
  pickView.pointScale = pointScale.value;
  pickView.pixelRatio = renderer.getPixelRatio();
  needsFrame = true;
}
addEventListener('resize', resize);

resize();
updateLegend();
updatePointStyles();
if (location.hash) followAddress();

renderer.setAnimationLoop((now) => {
  if (morph) {
    const t = Math.min(1, (now - morph.start) / MORPH_MS);
    const eased = easeInOutCubic(Math.max(0, t));
    for (let i = 0; i < COUNT * 3; i++) positions[i] = morph.from[i] + (morph.to[i] - morph.from[i]) * eased;
    pointGeometry.attributes.position.needsUpdate = true;
    if (t >= 1) morph = null;
    needsFrame = true;
  }
  if (flight) {
    const t = Math.min(1, (now - flight.start) / FLY_MS);
    const eased = easeInOutCubic(Math.max(0, t));
    controls.target.lerpVectors(flight.targetFrom, flight.targetTo, eased);
    camera.position.lerpVectors(flight.cameraFrom, flight.cameraTo, eased);
    if (t >= 1) flight = null;
    needsFrame = true;
  }
  controls.update(); // applies damping and auto-rotation; fires 'change' if the camera moved
  if (!needsFrame) return;
  needsFrame = false;

  camera.updateMatrixWorld();
  projectPoints();
  if (selected >= 0) updateNeighborLines();
  updateLabels();
  renderer.render(scene, camera);
});
