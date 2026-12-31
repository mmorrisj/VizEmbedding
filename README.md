# VizEmbedding

An interactive 3D map of word embeddings, built with [three.js](https://threejs.org).
278 words are placed by meaning using the `all-MiniLM-L6-v2` sentence-transformers model.

## View it

See it live at <https://mmorrisj.github.io/VizEmbedding/>, or open `embedding-map.html` in a browser.
It needs internet access, because three.js loads from a CDN.

- Drag to rotate, scroll to zoom, click a point to see its eight closest words
- Type in the search box to highlight every word containing that text, or click a category to isolate it
- Tick "Search by meaning" to find words by what they mean: "something to eat" finds pizza and soup
- Switch between a t-SNE layout ("Neighborhoods") and a PCA layout ("Raw projection")
- Share what you see: the page address links to the selected word, search and layout, such as
  <https://mmorrisj.github.io/VizEmbedding/#item=bat> or
  <https://mmorrisj.github.io/VizEmbedding/#search=something+to+eat&by=meaning>

## Learn how it works

[Five short lessons](https://mmorrisj.github.io/VizEmbedding/lessons/) teach embeddings on a 3D map of
2,000 real news headlines. Each has a Python notebook; see [`training/`](training/README.md).
You can also [explore all the headlines](https://mmorrisj.github.io/VizEmbedding/news/) on a map like this one.

## Change the words

Edit `words.json`, which maps each category name to a list of words or phrases. You can add,
remove or rename categories freely; the page takes its legend, colors and labels from the data.
A category can also be an object with optional settings:

```json
"Double meanings": {"words": ["bat", "crane"], "mixed": true, "color": "#c9c9c9"}
```

- `color` sets the category's color (`#rrggbb`). Without it the page picks one.
- `mixed` marks a category whose words don't share a meaning. It is drawn grey and gets no
  cluster label.

Then:

```
pip install -r requirements.txt
python embed.py
python build.py
```

`embed.py` also takes `--words`, `--out`, `--model`, `--layout`, `--search`, `--groups` and `--k` (neighbors stored per word); run
`python embed.py --help` for details.

The first run downloads the model if it isn't already cached.

### Search by meaning

Maps of words made with the default model, `all-MiniLM-L6-v2`, can also be searched by meaning. The
page then runs that model in the visitor's browser and highlights the eight closest words, however
far away they are. Ticking the box downloads about 30 MB from jsDelivr and Hugging Face; nothing is
downloaded before that, not even by a link to such a search, and what is typed stays in the browser
unless you share the page address, which includes it.

It can also be turned on for [your own embeddings](#search-your-own-embeddings-by-meaning) if they
came from the same model. No other model works, because the browser has to run the one that made them.

## Use your own embeddings

If you already have embeddings, from any model and of anything, skip the model step. They can be in
Parquet files, or in a NumPy file with a CSV of labels.

### From Parquet files

```
python embed.py --embeddings items.parquet
python build.py
```

Each file has one row per item, with these columns. Any others are ignored.

| Column | Holds | If yours has another name |
|---|---|---|
| `label` | The item's name | `--label-column title` |
| `embedding` | A list of numbers, the same length in every row | `--embedding-column vector` |
| `group` (optional) | Sets the color; see below if you have none | `--group-column team` |

If your data is split into parts, list the files or give the folder that holds them. A folder means
every Parquet file directly inside it, so check that it doesn't also hold, say, a test set.

```
python embed.py --embeddings part-1.parquet part-2.parquet
python embed.py --embeddings parts/
```

### From NumPy and CSV files

```
python embed.py --embeddings vectors.npy --labels labels.csv
python build.py
```

- `vectors.npy` is a 2D NumPy array, one row per item (`np.save("vectors.npy", array)`).
- `labels.csv` has one row per item **in the same order**, with a `label` column and an optional
  `group` column that sets the color. Items without a group are drawn grey.

```csv
label,group
Refund not received,Billing
App crashes on login,Bugs
```

### Either way

Rows are scaled to unit length, because similarity is measured as the cosine. This overwrites
`data.json`; to leave it alone, see [Keep your map out of this repository](#keep-your-map-out-of-this-repository).

### Show more about each item

`--details` adds columns from the Parquet files or `labels.csv` to the side panel, shown when an
item is selected. A value that is a web address becomes a link.

```
python embed.py --embeddings tickets.parquet --details text url
```

These columns become part of the page and its data, so anyone who can open it can read them all.
For more than a few thousand items with long text, use the split build, which loads them only when
an item is first opened.

### Search your own embeddings by meaning

If your vectors were made with `sentence-transformers/all-MiniLM-L6-v2`, add `--search-by-meaning`:

```
python embed.py --embeddings tickets.parquet --search-by-meaning
```

- **Check the model.** `embed.py` can only check that the vectors have 384 dimensions. Vectors from
  another model of that size are accepted, and the results are then nonsense.
- **The vectors become part of the page.** Anyone who can open it can download them, and text can be
  partly recovered from its embedding. Leave this off if the embedded text is more private than the
  labels.
- **It adds about 0.4 MB per 1,000 items.** For more than a few thousand, use the split build, which
  loads them only when someone turns the search on.

### Items without groups

If none of your items has a group, `embed.py` finds up to 30 by position on the map and names each
after the words that set it apart, such as "station, railway, route". Treat them as a guide to the
map, not as real categories. `--groups 12` asks for that many, replacing any groups in the data.
`--groups 0` turns this off. If only some items have a group, the rest are drawn grey.

### Large datasets

Up to 5,000 items, the "Neighborhoods" view uses t-SNE. Above that it uses UMAP, which is much
faster. Choose one yourself with `--layout tsne` or `--layout umap`.

Up to 50,000 items, nearest neighbors are exact. Above that `embed.py` uses an approximate search,
which can miss a few. It checks a sample against exact search and prints the share it found. Use
`--search exact` or `--search approximate` to choose. On a 4-core machine with 384-dimension embeddings:

| Items | Layout | Time | Peak memory |
|---|---|---|---|
| 5,000 | t-SNE | about 1.5 minutes | |
| 5,000 | UMAP | a few seconds | 0.4 GB |
| 50,000 | UMAP | about 30 seconds | 0.8 GB |
| 200,000 | UMAP, approximate search | about 1 minute | 2.8 GB |

The first UMAP run takes about 20 seconds longer while it compiles, and the first approximate
search over a minute longer. The more items there are, the
fewer of each item's true neighbors a 3D layout can keep; the page shows the percentage. The side
panel's neighbors come from the search, not the layout, and their scores are always exact. Points are drawn smaller on maps of more than
300 items, so clusters do not merge into solid blobs. For large maps, use the split build below.

## Change the page's wording

Edit `page.json`, then run `python build.py`. There is no need to run `embed.py` again.

```json
{"title": "Support tickets", "item": "ticket", "items": "tickets", "example": "refund"}
```

- `title` is the heading and the browser tab title.
- `item` and `items` are the singular and plural name for a point. `items` defaults to `item` + "s".
- `example` is the hint in the search box. Leave it out for none.
- `description` replaces the sentence after "278 words placed by meaning."
- `links` lists other pages at the end of the panel, such as `{"Help": "https://example.org/help"}`.
  This repository's `page.json` links to its own site, so change or remove that for your map.

## Keep your map out of this repository

`data.json`, `page.json` and `embedding-map.html` are committed, and the first two are published on
the live site. For private data, or to keep several maps, put the files somewhere else:

```
mkdir -p ~/maps
python embed.py --embeddings items.parquet --out ~/maps/tickets.json
python build.py --data ~/maps/tickets.json --page ~/maps/tickets-page.json --out ~/maps/tickets.html
```

`--page` takes a file like `page.json` above. Without it, the page keeps the wording and links in `page.json`.
Without `--split`, both options need `--out`, so they can't replace the committed page by accident.

## Larger maps: the split build

`python build.py` inlines all the data into one HTML file, which is convenient but grows quickly:
a 50,000-word map is an 8 MB page. For larger maps, build a folder instead:

```
python build.py --split
```

This writes `dist/index.html` (about 32 KB) and `dist/data/`, which holds the same data as compact
binary files. The same 50,000-word map is about 4 MB in total and loads faster. Browsers will not
load those files from disk, so serve the folder over HTTP:

```
python -m http.server --directory dist
```

Then open http://localhost:8000. Any static host works the same way. Both builds show exactly the
same map. `--out` changes where either build is written.

## Hosting on GitHub Pages

The CI workflow builds the split site on every push to `main` and, once tests pass, deploys it to
GitHub Pages. To turn that on, go to the repository's **Settings → Pages** and set **Source** to
**GitHub Actions**. Until then the deploy step is skipped with a notice. After enabling it, push to
`main` or run the CI workflow by hand from the **Actions** tab.

Two things to know first:

- A Pages site is public: anyone with the URL can see the page and its data, even when the
  repository is private.
- Pages on a private repository needs a paid GitHub plan.

## Files

| File | Purpose |
|---|---|
| `words.json` | The words to map, grouped by category |
| `page.json` | The page's title and wording |
| `embed.py` | Embeds the words or reads your own embeddings, computes the 3D layouts and nearest neighbors, writes `data.json` |
| `template.html` | The page's HTML and CSS, with placeholders for the script and data |
| `app.js` | The three.js code: scene, labels and the side panel |
| `dataset.js` | Loads the data, inlined or from the split build's binary files, into typed arrays |
| `labels.js` | Shortens or moves names so they fit on the screen; a pure function, imported by `app.js` |
| `link.js` | Turns the selected item, search and layout into a link and back; pure functions, imported by `app.js` |
| `meaning.js` | Search by meaning: loads the model in the browser and finds the closest items; imported by `app.js` |
| `search.js` | Finds items by name; a pure function, imported by `app.js` |
| `view.js` | Works out how far away the camera must be for the map to fit the screen; a pure function, imported by `app.js` |
| `picking.js` | Works out point sizes and which point is under the pointer; pure functions, imported by `app.js` |
| `build.py` | Builds the page: one self-contained `embedding-map.html`, or with `--split` a `dist/` folder |
| `embedding-map.html` | The built page (generated, don't edit directly) |
| `training/` | The training module: lessons, notebooks and their tests |
| `browser_tests/` | Opens the built site in a real browser |
| `tests/` | Unit tests for `embed.py` and `build.py` (pytest), and `picking.js`, `labels.js`, `link.js`, `search.js`, `meaning.js`, `view.js` and `dataset.js` (Node) |

## Tests

Python (`embed.py` and `build.py`):

```
pip install -r requirements-dev.txt
pytest
```

JavaScript (`picking.js`, `link.js`, `search.js`, `meaning.js`, `view.js` and `dataset.js`), with Node 18 or newer and nothing to install. One test
runs `build.py`, so `python3` must be on the path:

```
npm test
```

The Python tests use synthetic vectors, so they don't download the model. One of them fails if
`embedding-map.html` is out of date; run `python build.py` to fix it.

Browser check of the whole site, which needs internet access: it opens both maps and the lessons at
desktop and phone sizes, searches, and fails on page errors or labels that run off the screen.

```
pip install -r browser_tests/requirements.txt
playwright install chromium
python build.py --split --out _site
python training/build_lessons.py --out _site/lessons/index.html
python build.py --split --data training/data/news_map.json --page training/news_page.json --out _site/news
pytest browser_tests
```

GitHub Actions runs all of these on every pull request and on pushes to `main`
(`.github/workflows/ci.yml`). The site is only deployed if they pass.

## Reading the map

Position comes from the model; color is a category assigned by hand. Each word has 384
dimensions, so any 3D layout is approximate. t-SNE keeps about 60% of each word's true
nearest neighbors and PCA about 27%. The similarity scores in the side panel use all 384.
