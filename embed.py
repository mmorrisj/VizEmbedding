"""Embed words with a local model, or read your own embeddings, lay them out in 3D, write data.json.

Usage: python embed.py [--words words.json] [--out data.json] [--model NAME] [--k 8] [--layout auto]
       python embed.py --embeddings vectors.npy --labels labels.csv [--out data.json] [--model NAME] [--k 8]
       python embed.py --embeddings items.parquet [more.parquet ...] [--label-column label] [--group-column group]
                       [--embedding-column embedding]
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

if TYPE_CHECKING:
    import pyarrow as pa

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # meaning.js runs a browser version of this one
SEARCH_DIMS = 384  # the length of that model's vectors
DEFAULT_K = 8
LAYOUT_RADIUS = 50  # scene units that the 95th-percentile point sits from the origin
TSNE_PERPLEXITY = 18
TSNE_SEED = 7
TSNE_MAX_POINTS = 5000  # above this, --layout auto uses UMAP, which is far faster
UMAP_NEIGHBORS = 15  # counts the point itself
UMAP_SEED = 7
EXACT_MAX_POINTS = 50_000  # above this, --search auto uses the approximate search
ANN_CANDIDATES = 30  # neighbours the approximate search tracks per point; more is slower but finds more
ANN_SEED = 7
MAX_AUTO_GROUPS = 30  # more colours than this are hard to tell apart
GROUP_SEED = 7
GROUP_NAME_LENGTH = 40
GROUP_KEYS = {"words", "color", "mixed"}
UNGROUPED = "Ungrouped"  # group for labels without one
PARQUET_SUFFIXES = (".parquet", ".pq")
HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")


@dataclass(frozen=True)
class Group:
    """A category of words as the page shows it."""

    name: str
    color: str | None = None  # "#rrggbb"; None lets the page pick one
    mixed: bool = False  # members do not share a meaning: drawn grey, no cluster label


def load_groups(path: str | Path) -> tuple[list[str], list[int], list[Group]]:
    """Read the words file and return (words, group index per word, groups).

    Each entry maps a group name to either a list of words, or an object
    {"words": [...], "color": "#rrggbb", "mixed": true} where color and mixed are optional.
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: expected a non-empty object mapping group names to word lists")
    words: list[str] = []
    group: list[int] = []
    groups: list[Group] = []
    for gi, (name, spec) in enumerate(raw.items()):
        if isinstance(spec, list):
            spec = {"words": spec}
        if not isinstance(spec, dict) or set(spec) - GROUP_KEYS:
            raise ValueError(f"{path}: group {name!r} must be a list of words or an object with keys {sorted(GROUP_KEYS)}")
        members, color, mixed = spec.get("words"), spec.get("color"), spec.get("mixed", False)
        if not isinstance(members, list) or not members or not all(isinstance(w, str) and w for w in members):
            raise ValueError(f"{path}: group {name!r} must have a non-empty list of non-empty strings")
        if color is not None and not (isinstance(color, str) and HEX_COLOR.fullmatch(color)):
            raise ValueError(f"{path}: group {name!r} color must look like \"#1a2b3c\", got {color!r}")
        if not isinstance(mixed, bool):
            raise ValueError(f"{path}: group {name!r} mixed must be true or false")
        words.extend(members)
        group.extend([gi] * len(members))
        groups.append(Group(name, color, mixed))
    duplicates = sorted(w for w, n in Counter(words).items() if n > 1)
    if duplicates:
        raise ValueError(f"{path}: duplicate words: {', '.join(duplicates)}")
    return words, group, groups


def number_groups(names: list[str]) -> tuple[list[int], list[Group]]:
    """Number groups in order of first appearance. A blank name means the mixed "Ungrouped" group."""
    index: dict[str, int] = {}
    group = [index.setdefault(name.strip() or UNGROUPED, len(index)) for name in names]
    return group, [Group(name, mixed=name == UNGROUPED) for name in index]


def load_labels(path: str | Path) -> tuple[list[str], list[int], list[Group]]:
    """Read a CSV with a `label` column and an optional `group` column, one row per embedding.

    Returns the same shape as load_groups. Unlike words, labels may repeat.
    """
    labels: list[str] = []
    names: list[str] = []
    with open(path, encoding="utf-8-sig", newline="") as f:  # -sig: Excel writes a BOM
        reader = csv.DictReader(f)
        if "label" not in (reader.fieldnames or []):
            raise ValueError(f"{path}: expected a header row with a 'label' column and optionally 'group'")
        for row in reader:
            label = (row["label"] or "").strip()
            if not label:
                raise ValueError(f"{path}: empty label on line {reader.line_num}")
            labels.append(label)
            names.append(row.get("group") or "")
    return labels, *number_groups(names)


def load_embeddings(path: str | Path, count: int) -> np.ndarray:
    """Read a .npy array with one row per label and return it as unit-length float32 rows."""
    E = np.load(path, allow_pickle=False)  # pickled arrays can run code when loaded
    if not isinstance(E, np.ndarray) or E.ndim != 2 or E.dtype.kind not in "fiu":
        raise ValueError(f"{path}: expected a .npy file holding a 2D array of real numbers")
    if len(E) != count:
        raise ValueError(f"{path}: has {len(E)} rows but there are {count} labels")
    return to_unit_rows(E, path)


def to_unit_rows(E: np.ndarray, path: str | Path) -> np.ndarray:
    """Return E as unit-length float32 rows. `path` is where it came from, for error messages."""
    if E.shape[1] < 3:
        raise ValueError(f"{path}: embeddings need at least 3 dimensions, got {E.shape[1]}")
    E = E.astype(np.float32)
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    bad = np.flatnonzero(~np.isfinite(norms[:, 0]) | (norms[:, 0] == 0))
    if len(bad):
        raise ValueError(f"{path}: row {bad[0]} (counting from 0) is all zeros or not finite; {len(bad)} such rows")
    # Leave unit-length input untouched so that it gives exactly the same map as embedding directly.
    return E if np.allclose(norms, 1) else E / norms


def parquet_files(paths: list[str]) -> list[Path]:
    """List the Parquet files named by `paths`, replacing each folder with the files directly inside it."""
    files: list[Path] = []
    for path in map(Path, paths):
        if not path.is_dir():
            files.append(path)
            continue
        # Names starting with . or _ are bookkeeping files left by macOS, Spark and similar.
        inside = sorted(p for p in path.iterdir() if p.suffix.lower() in PARQUET_SUFFIXES and p.name[0] not in "._")
        if not inside:
            raise ValueError(f"{path}: no Parquet files in this folder")
        files.extend(inside)
    repeated = [str(p) for p, n in Counter(p.resolve() for p in files).items() if n > 1]
    if repeated:
        raise ValueError(f"given more than once: {', '.join(repeated)}")
    return files


def load_parquet(
    paths: list[str] | list[Path], label_column: str = "label", group_column: str | None = None,
    embedding_column: str = "embedding",
) -> tuple[list[str], list[int], list[Group], np.ndarray]:
    """Read labels, groups and embeddings from Parquet files, one item per row, in the order given.

    Returns (labels, group index per label, groups, embeddings), as load_labels and load_embeddings
    do. With no group_column, a column called "group" is used in the files that have one.
    """
    import pyarrow.parquet as pq  # only needed here

    labels: list[str] = []
    names: list[str] = []
    E = None
    total = sum(pq.read_metadata(path).num_rows for path in paths)
    for path in paths:
        part_labels, part_names, part = read_parquet_file(path, label_column, group_column, embedding_column)
        if not part_labels:
            continue
        if E is None:  # filled file by file, so the vectors are never all held twice
            E = np.empty((total, part.shape[1]), dtype=np.float32)
        if part.shape[1] != E.shape[1]:
            raise ValueError(f"{path}: embeddings have {part.shape[1]} dimensions, but earlier files have {E.shape[1]}")
        E[len(labels):len(labels) + len(part)] = part
        labels += part_labels
        names += part_names
    if E is None:
        raise ValueError(f"{', '.join(map(str, paths))}: has no rows")
    return labels, *number_groups(names), E


def read_parquet_file(
    path: str | Path, label_column: str, group_column: str | None, embedding_column: str
) -> tuple[list[str], list[str], np.ndarray | None]:
    """Read one file for load_parquet; return (labels, group names, embeddings), or no embeddings if it is empty."""
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as file:
        available = file.schema_arrow.names
        if group_column is None and "group" in available:
            group_column = "group"
        columns = [c for c in (label_column, group_column, embedding_column) if c is not None]
        check_columns(path, columns, available)
        table = file.read(columns=list(dict.fromkeys(columns)))
    if not len(table):
        return [], [], None

    def text(column: str) -> list[str]:
        return ["" if value is None else str(value).strip() for value in table[column].to_pylist()]

    labels = text(label_column)
    if "" in labels:
        raise ValueError(f"{path}: empty {label_column} in row {labels.index('')} (counting from 0)")
    names = text(group_column) if group_column else [""] * len(labels)
    return labels, names, to_unit_rows(vectors_from_arrow(table[embedding_column], path), path)


def load_details(paths: list[str] | list[Path], columns: list[str]) -> dict:
    """Read extra columns to show with each item, from Parquet files or a labels CSV, in the same row order.

    Returns {"columns": [name, ...], "rows": [[text, ...], ...]}; missing values become "".
    """
    rows: list[list[str]] = []
    for path in paths:
        if Path(path).suffix.lower() in PARQUET_SUFFIXES:
            import pyarrow.parquet as pq

            with pq.ParquetFile(path) as file:
                check_columns(path, columns, file.schema_arrow.names)
                table = file.read(columns=list(dict.fromkeys(columns)))
            values = [table[column].to_pylist() for column in columns]
        else:
            with open(path, encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                check_columns(path, columns, list(reader.fieldnames or []))
                records = list(reader)
            values = [[record[column] for record in records] for column in columns]
        rows += [["" if value is None else str(value).strip() for value in row] for row in zip(*values)]
    return {"columns": columns, "rows": rows}


def check_columns(path: str | Path, wanted: list[str], available: list[str]) -> None:
    missing = [c for c in wanted if c not in available]
    if missing:
        raise ValueError(f"{path}: no column named {', '.join(missing)}; it has: {', '.join(available)}")


def vectors_from_arrow(column: pa.ChunkedArray, path: str | Path) -> np.ndarray:
    """Turn a Parquet column holding one list of numbers per row into a 2D float32 array."""
    import pyarrow as pa
    import pyarrow.compute as pc

    kind = column.type
    is_list = pa.types.is_list(kind) or pa.types.is_large_list(kind) or pa.types.is_fixed_size_list(kind)
    if not is_list or not (pa.types.is_floating(kind.value_type) or pa.types.is_integer(kind.value_type)):
        raise ValueError(f"{path}: the embedding column must hold a list of numbers in each row, not {kind}")
    if column.null_count:
        raise ValueError(f"{path}: {column.null_count} rows have no embedding")
    sizes = pc.unique(pc.list_value_length(column)).to_pylist()
    if len(sizes) > 1:
        raise ValueError(f"{path}: embeddings must all be the same length, found lengths {sorted(sizes)[:5]}")
    E = np.empty((len(column), sizes[0]), dtype=np.float32)
    start = 0
    for chunk in column.chunks:  # copied piece by piece, so the whole column is never held twice
        values = chunk.flatten()
        if values.null_count:
            raise ValueError(f"{path}: some embeddings contain missing values")
        E[start:start + len(chunk)] = values.to_numpy(zero_copy_only=False).reshape(len(chunk), sizes[0])
        start += len(chunk)
    return E


def embed_words(words: list[str], model: str = DEFAULT_MODEL) -> np.ndarray:
    """Return unit-length embeddings, one row per word."""
    from sentence_transformers import SentenceTransformer  # heavy import, only needed here

    return SentenceTransformer(model, device="cpu").encode(words, normalize_embeddings=True)


def exact_neighbors_of(rows: np.ndarray, E: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Compare the given rows with every row; return (indices, similarities) of each one's k nearest others."""
    S = E[rows] @ E.T
    S[np.arange(len(rows)), rows] = -np.inf  # a point is not its own neighbour
    top = np.sort(np.argpartition(S, len(E) - k, axis=1)[:, len(E) - k:], axis=1)
    sim = np.take_along_axis(S, top, axis=1)
    order = np.argsort(-sim, axis=1, kind="stable")
    return np.take_along_axis(top, order, axis=1), np.take_along_axis(sim, order, axis=1)


def check_k(k: int, n: int) -> None:
    if not 0 < k < n:
        raise ValueError(f"k must be between 1 and {n - 1}, got {k}")


def nearest_neighbors(E: np.ndarray, k: int, block: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Return (indices, cosine similarities) of each row's k nearest other rows, nearest first.

    The search is exact. It compares a block of rows at a time, so memory grows with N, not N squared.
    """
    n = len(E)
    check_k(k, n)
    idx = np.empty((n, k), dtype=np.int64)
    sim = np.empty((n, k), dtype=E.dtype)
    for start in range(0, n, block):
        rows = np.arange(start, min(start + block, n))
        idx[rows], sim[rows] = exact_neighbors_of(rows, E, k)
    return idx, sim


def approximate_neighbors(E: np.ndarray, k: int, block: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Like nearest_neighbors, but far faster on large inputs and may miss a few true neighbours.

    The similarities are exact for the neighbours found. E must have unit-length rows.
    """
    from pynndescent import NNDescent  # slow import, only needed here

    n = len(E)
    check_k(k, n)
    # Searching for more than k improves accuracy. The result usually lists each point itself first.
    candidates = min(max(ANN_CANDIDATES, 2 * (k + 1)), n)
    found, _ = NNDescent(E, metric="dot", n_neighbors=candidates, random_state=ANN_SEED).neighbor_graph
    idx = np.empty((n, k), dtype=np.int64)
    sim = np.empty((n, k), dtype=E.dtype)
    for start in range(0, n, block):
        rows = np.arange(start, min(start + block, n))
        near = found[rows]
        S = np.einsum("ij,ikj->ik", E[rows], E[near])
        S[(near == rows[:, None]) | (near < 0)] = -np.inf  # itself, or a slot the search left empty
        order = np.argsort(-S, axis=1, kind="stable")[:, :k]
        idx[rows], sim[rows] = np.take_along_axis(near, order, axis=1), np.take_along_axis(S, order, axis=1)
        short = rows[np.isinf(sim[rows, -1])]
        if len(short):  # too few found: search those rows exactly
            idx[short], sim[short] = exact_neighbors_of(short, E, k)
    return idx, sim


def estimate_recall(E: np.ndarray, idx: np.ndarray, sample: int = 1000) -> float:
    """Fraction of true nearest neighbours that idx contains, measured on a random sample of rows."""
    rows = np.random.default_rng(ANN_SEED).choice(len(E), min(sample, len(E)), replace=False)
    hits = 0
    for part in np.array_split(rows, max(1, len(rows) // 250)):
        true, _ = exact_neighbors_of(part, E, idx.shape[1])
        hits += sum(len(set(a) & set(b)) for a, b in zip(true.tolist(), idx[part].tolist()))
    return hits / (len(rows) * idx.shape[1])


def layout_pca(E: np.ndarray) -> tuple[np.ndarray, float]:
    """Project to 3D with PCA. Returns (coordinates, fraction of variance explained)."""
    pca = PCA(3, random_state=0)
    return pca.fit_transform(E), float(pca.explained_variance_ratio_.sum())


def layout_tsne(E: np.ndarray) -> np.ndarray:
    """Project to 3D with t-SNE on cosine distance."""
    perplexity = min(TSNE_PERPLEXITY, (len(E) - 1) / 3)  # t-SNE needs it well below the point count
    tsne = TSNE(3, metric="cosine", init="pca", perplexity=perplexity, random_state=TSNE_SEED)
    return tsne.fit_transform(E)


def layout_umap(E: np.ndarray, nn_idx: np.ndarray, nn_sim: np.ndarray) -> np.ndarray:
    """Project to 3D with UMAP, reusing neighbours that were already found."""
    import umap  # slow import, only needed here

    k = min(UMAP_NEIGHBORS - 1, nn_idx.shape[1], len(E) - 2)
    # UMAP expects each point to be listed first among its own neighbours, at distance 0.
    knn_idx = np.column_stack([np.arange(len(E)), nn_idx[:, :k]])
    knn_dist = np.column_stack([np.zeros(len(E)), np.maximum(1 - nn_sim[:, :k], 0)]).astype(np.float32)
    # A fixed seed makes the map reproducible and limits UMAP to one core.
    reducer = umap.UMAP(n_components=3, n_neighbors=k + 1, metric="cosine", init="pca", random_state=UMAP_SEED,
                        n_jobs=1, precomputed_knn=(knn_idx, knn_dist, None),
                        compatibility_layout=False)  # newer algorithm: faster and better on large maps
    with warnings.catch_warnings():
        # The missing search index only matters for adding points later, which we don't do.
        warnings.filterwarnings("ignore", message=".*knn_search_index.*")
        return reducer.fit_transform(E)


def fit_to_scene(X: np.ndarray) -> np.ndarray:
    """Centre a layout and scale it so 95% of points lie within LAYOUT_RADIUS of the origin."""
    X = X - X.mean(0)
    return X * (LAYOUT_RADIUS / np.percentile(np.linalg.norm(X, axis=1), 95))


def neighbors_kept(X: np.ndarray, nn_idx: np.ndarray) -> float:
    """Mean fraction of each point's true nearest neighbours that are also nearest in layout X."""
    k = nn_idx.shape[1]
    near = NearestNeighbors(n_neighbors=k, algorithm="kd_tree").fit(X).kneighbors(return_distance=False)
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(near.tolist(), nn_idx.tolist())]))


def find_groups(labels: list[str], E: np.ndarray, near: np.ndarray, count: int) -> tuple[list[int], list[Group]]:
    """Split items into `count` groups by position in the layout `near`, largest first, and name them.

    Grouping by layout keeps each colour together on the map. It also matched the known topics of a
    real dataset better than grouping by embedding, or than density-based clustering.
    """
    if not 0 < count <= len(labels):
        raise ValueError(f"the number of groups must be between 1 and {len(labels)}, got {count}")
    found = KMeans(count, n_init=4, random_state=GROUP_SEED).fit_predict(near)
    sizes = np.bincount(found, minlength=count)
    order = [g for g in np.argsort(-sizes, kind="stable") if sizes[g]]  # coinciding points can leave a group empty
    group = np.argsort(order)[np.searchsorted(np.sort(order), found)]
    return group.tolist(), [Group(name) for name in name_groups(labels, E, group)]


def name_groups(labels: list[str], E: np.ndarray, group: np.ndarray) -> list[str]:
    """Name each group after up to three words that set it apart, or else its most typical item."""
    try:
        counter = CountVectorizer(binary=True, min_df=2, stop_words="english", token_pattern=r"\b[^\W\d_]{3,}\b")
        uses = counter.fit_transform(labels)
        vocabulary = counter.get_feature_names_out()
    except ValueError:  # no word appears in two labels
        uses = None
    names: list[str] = []
    for g in range(group.max() + 1):
        members = np.flatnonzero(group == g)
        words: list[str] = []
        if uses is not None:
            counts = np.asarray(uses[members].sum(axis=0)).ravel()
            share, overall = counts / len(members), np.asarray(uses.mean(axis=0)).ravel()
            score = share * np.log(np.maximum(share, 1e-12) / overall)
            for i in np.argsort(-score, kind="stable"):
                if len(words) == 3 or score[i] <= 0 or counts[i] < 2:
                    break
                if not any(vocabulary[i].startswith(w) or w.startswith(vocabulary[i]) for w in words):  # atm, atms
                    words.append(vocabulary[i])
        typical = labels[members[np.argmax(E[members] @ E[members].mean(axis=0))]]
        name = ", ".join(words) or typical
        name = name if len(name) <= GROUP_NAME_LENGTH else name[:GROUP_NAME_LENGTH - 1].rstrip() + "…"
        repeats = sum(other == name or other.startswith(f"{name} (") for other in names)
        names.append(f"{name} ({repeats + 1})" if repeats else name)
    return names


def build_payload(
    *,
    model: str,
    words: list[str],
    group: list[int],
    groups: list[Group],
    E: np.ndarray,
    near: np.ndarray,
    method: str,
    pca: np.ndarray,
    nn_idx: np.ndarray,
    nn_sim: np.ndarray,
    auto_groups: bool = False,
) -> dict:
    """Assemble the JSON-serialisable structure that the page reads.

    `near` is the neighbourhood layout and `method` says what made it, "tsne" or "umap". Either way it
    is stored under the key "tsne", the name the data format has always used for that layout.
    """
    return dict(
        model=model.split("/")[-1],
        dims=int(E.shape[1]),
        groups=[g.name for g in groups],
        words=words,
        group=group,
        tsne=fit_to_scene(near).round(2).tolist(),
        pca=fit_to_scene(pca).round(2).tolist(),
        kept=dict(tsne=round(neighbors_kept(near, nn_idx), 3), pca=round(neighbors_kept(pca, nn_idx), 3)),
        nn=[[[int(j), round(float(s), 3)] for j, s in zip(row_i, row_s)] for row_i, row_s in zip(nn_idx, nn_sim)],
        colors=[g.color for g in groups],
        mixed=[g.mixed for g in groups],
        method=method,
        autoGroups=auto_groups,
    )


def report(payload: dict, E: np.ndarray, pca_variance: float, nn_idx: np.ndarray, nn_sim: np.ndarray) -> None:
    """Print a short sanity summary; words in mixed groups are listed with their neighbours."""
    words, g = payload["words"], np.array(payload["group"])
    print(len(words), "words", E.shape, "layout", payload["method"], "pca var", round(pca_variance, 3), "kept", payload["kept"])
    labelled = ~np.array(payload["mixed"])[g]
    if labelled.any():
        print("top neighbour in same group:", (g[nn_idx[:, 0]] == g)[labelled].mean().round(3))
    for i in np.flatnonzero(~labelled)[:6]:
        print(words[i], [(words[j], round(float(s), 2)) for j, s in zip(nn_idx[i][:5], nn_sim[i][:5])])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--words", help="JSON file mapping group names to word lists (default: words.json)")
    parser.add_argument("--embeddings", nargs="+", metavar="PATH",
                        help="use these embeddings instead of a model: a .npy file with --labels, or one or more "
                             ".parquet files, or folders of them, that also hold the labels")
    parser.add_argument("--labels", help="CSV for .npy --embeddings, in the same row order: label and optional group columns")
    parser.add_argument("--label-column", help="Parquet column with the labels (default: label)")
    parser.add_argument("--group-column", help="Parquet column with the groups (default: group, if there is one)")
    parser.add_argument("--embedding-column", help="Parquet column with the vectors (default: embedding)")
    parser.add_argument("--out", default="data.json", help="where to write the page data")
    parser.add_argument("--model", help="sentence-transformers model name; with --embeddings, just the name to record "
                                        f"(default: {DEFAULT_MODEL}, or the name of the first embeddings file or folder)")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="nearest neighbours to store per word")
    parser.add_argument("--layout", choices=["auto", "tsne", "umap"], default="auto",
                        help=f"neighbourhood layout; auto is t-SNE up to {TSNE_MAX_POINTS} points, then UMAP")
    parser.add_argument("--search", choices=["auto", "exact", "approximate"], default="auto",
                        help=f"nearest-neighbour search; auto is exact up to {EXACT_MAX_POINTS} points, then approximate")
    parser.add_argument("--groups", type=int, metavar="N",
                        help="find N groups automatically, ignoring any in the data; 0 never does. By default "
                             "groups are found only when the data has none")
    parser.add_argument("--details", nargs="+", metavar="COLUMN",
                        help="extra columns of the Parquet files or --labels CSV to show when an item is selected; "
                             "they become part of the page, so leave out anything its readers should not see")
    parser.add_argument("--search-by-meaning", action="store_true",
                        help=f"let the page search --embeddings by meaning. Only for vectors made with {DEFAULT_MODEL}, "
                             "which become part of the page; words embedded with that model always have it")
    args = parser.parse_args(argv)
    if args.groups is not None and args.groups < 0:
        parser.error("--groups cannot be negative")
    are_parquet = [Path(p).is_dir() or Path(p).suffix.lower() in PARQUET_SUFFIXES for p in args.embeddings or []]
    parquet = any(are_parquet)
    if len(are_parquet) > 1 and not all(are_parquet):
        parser.error("only .parquet files, or folders of them, can be given together in --embeddings")
    columns = {name: value for name in ("label_column", "group_column", "embedding_column")
               if (value := getattr(args, name)) is not None}
    if parquet and args.labels:
        parser.error("--labels is not used with a Parquet file, which holds its own labels; see --label-column")
    if columns and not parquet:
        parser.error("--label-column, --group-column and --embedding-column need a .parquet file in --embeddings")
    if not parquet and bool(args.embeddings) != bool(args.labels):
        parser.error("--embeddings and --labels must be used together, unless the embeddings are a .parquet file")
    if args.details and not args.embeddings:
        parser.error("--details needs --embeddings; words have no other columns")
    if args.search_by_meaning and not args.embeddings and args.model not in (None, DEFAULT_MODEL):
        parser.error(f"--search-by-meaning needs the default model, {DEFAULT_MODEL}")
    if args.embeddings and args.words:
        parser.error("--words cannot be combined with --embeddings; the names come with the embeddings")

    if parquet:
        first = Path(args.embeddings[0])
        model = args.model or (first.resolve().name if first.is_dir() else first.stem)
        sources = parquet_files(args.embeddings)
        words, group, groups, E = load_parquet(sources, **columns)
    elif args.embeddings:
        model = args.model or Path(args.embeddings[0]).stem
        sources = [args.labels]
        words, group, groups = load_labels(args.labels)
        E = load_embeddings(args.embeddings[0], len(words))
    else:
        model = args.model or DEFAULT_MODEL
        words, group, groups = load_groups(args.words or "words.json")
        E = embed_words(words, model)
    searchable = args.search_by_meaning if args.embeddings else model == DEFAULT_MODEL
    if args.search_by_meaning and E.shape[1] != SEARCH_DIMS:
        raise ValueError(f"these embeddings have {E.shape[1]} dimensions, but --search-by-meaning needs the "
                         f"{SEARCH_DIMS} of {DEFAULT_MODEL}")
    details = load_details(sources, args.details) if args.details else None  # now, so mistakes show early
    method = args.layout
    if method == "auto":
        method = "tsne" if len(E) <= TSNE_MAX_POINTS else "umap"
    # One search serves both the page and UMAP, which may want more neighbours than the page shows.
    wanted = max(args.k, min(UMAP_NEIGHBORS - 1, len(E) - 1)) if method == "umap" else args.k
    approximate = args.search == "approximate" or (args.search == "auto" and len(E) > EXACT_MAX_POINTS)
    all_idx, all_sim = (approximate_neighbors if approximate else nearest_neighbors)(E, wanted)
    nn_idx, nn_sim = all_idx[:, :args.k], all_sim[:, :args.k]
    if approximate:
        print(f"approximate search found {estimate_recall(E, nn_idx):.1%} of true nearest neighbours (estimated)")
    pca, pca_variance = layout_pca(E)
    near = layout_tsne(E) if method == "tsne" else layout_umap(E, all_idx, all_sim)
    find = args.groups
    if find is None:
        ungrouped = [g.name for g in groups] == [UNGROUPED]
        find = min(MAX_AUTO_GROUPS, max(1, round((len(E) / 2) ** 0.5))) if ungrouped else 0
    if find:
        group, groups = find_groups(words, E, near, find)
    payload = build_payload(auto_groups=bool(find), model=model, words=words, group=group, groups=groups,
                            E=E, near=near, method=method, pca=pca, nn_idx=nn_idx, nn_sim=nn_sim)
    if details:
        payload["details"] = details
    if searchable:
        payload["vectors"] = base64.b64encode((E * 127).round().astype(np.int8).tobytes()).decode("ascii")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    report(payload, E, pca_variance, nn_idx, nn_sim)


if __name__ == "__main__":
    main()
