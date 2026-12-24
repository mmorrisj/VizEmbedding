"""Embed words with a local model, or read your own embeddings, lay them out in 3D, write data.json.

Usage: python embed.py [--words words.json] [--out data.json] [--model NAME] [--k 8] [--layout auto]
       python embed.py --embeddings vectors.npy --labels labels.csv [--out data.json] [--model NAME] [--k 8]
       python embed.py --embeddings items.parquet [--label-column label] [--group-column group]
                       [--embedding-column embedding]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

if TYPE_CHECKING:
    import pyarrow as pa

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_K = 8
LAYOUT_RADIUS = 50  # scene units that the 95th-percentile point sits from the origin
TSNE_PERPLEXITY = 18
TSNE_SEED = 7
TSNE_MAX_POINTS = 5000  # above this, --layout auto uses UMAP, which is far faster
UMAP_NEIGHBORS = 15  # counts the point itself
UMAP_SEED = 7
GROUP_KEYS = {"words", "color", "mixed"}
UNGROUPED = "Ungrouped"  # group for labels without one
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


def load_parquet(
    path: str | Path, label_column: str = "label", group_column: str | None = None, embedding_column: str = "embedding"
) -> tuple[list[str], list[int], list[Group], np.ndarray]:
    """Read labels, groups and embeddings from one Parquet file, one item per row.

    Returns (labels, group index per label, groups, embeddings), as load_labels and load_embeddings
    do. With no group_column, a column called "group" is used if there is one.
    """
    import pyarrow.parquet as pq  # only needed here

    with pq.ParquetFile(path) as file:
        available = file.schema_arrow.names
        if group_column is None and "group" in available:
            group_column = "group"
        columns = [c for c in (label_column, group_column, embedding_column) if c is not None]
        missing = [c for c in columns if c not in available]
        if missing:
            raise ValueError(f"{path}: no column named {', '.join(missing)}; it has: {', '.join(available)}")
        table = file.read(columns=list(dict.fromkeys(columns)))
    if not len(table):
        raise ValueError(f"{path}: has no rows")

    def text(column: str) -> list[str]:
        return ["" if value is None else str(value).strip() for value in table[column].to_pylist()]

    labels = text(label_column)
    if "" in labels:
        raise ValueError(f"{path}: empty {label_column} in row {labels.index('')} (counting from 0)")
    group, groups = number_groups(text(group_column) if group_column else [""] * len(labels))
    return labels, group, groups, to_unit_rows(vectors_from_arrow(table[embedding_column], path), path)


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


def nearest_neighbors(E: np.ndarray, k: int, block: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Return (indices, cosine similarities) of each row's k nearest other rows, nearest first.

    The search is exact. It compares a block of rows at a time, so memory grows with N, not N squared.
    """
    n = len(E)
    if not 0 < k < n:
        raise ValueError(f"k must be between 1 and {n - 1}, got {k}")
    idx = np.empty((n, k), dtype=np.int64)
    sim = np.empty((n, k), dtype=E.dtype)
    for start in range(0, n, block):
        S = E[start:start + block] @ E.T
        rows = np.arange(len(S))
        S[rows, start + rows] = -np.inf  # a point is not its own neighbour
        top = np.sort(np.argpartition(S, n - k, axis=1)[:, n - k:], axis=1)
        top_sim = np.take_along_axis(S, top, axis=1)
        order = np.argsort(-top_sim, axis=1, kind="stable")
        idx[start:start + len(S)] = np.take_along_axis(top, order, axis=1)
        sim[start:start + len(S)] = np.take_along_axis(top_sim, order, axis=1)
    return idx, sim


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
    parser.add_argument("--embeddings", help="use these embeddings instead of a model: a .npy file with "
                                             "--labels, or a .parquet file that also holds the labels")
    parser.add_argument("--labels", help="CSV for .npy --embeddings, in the same row order: label and optional group columns")
    parser.add_argument("--label-column", help="Parquet column with the labels (default: label)")
    parser.add_argument("--group-column", help="Parquet column with the groups (default: group, if there is one)")
    parser.add_argument("--embedding-column", help="Parquet column with the vectors (default: embedding)")
    parser.add_argument("--out", default="data.json", help="where to write the page data")
    parser.add_argument("--model", help="sentence-transformers model name; with --embeddings, just the name to record "
                                        f"(default: {DEFAULT_MODEL}, or the embeddings file's name)")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="nearest neighbours to store per word")
    parser.add_argument("--layout", choices=["auto", "tsne", "umap"], default="auto",
                        help=f"neighbourhood layout; auto is t-SNE up to {TSNE_MAX_POINTS} points, then UMAP")
    args = parser.parse_args(argv)
    parquet = bool(args.embeddings) and Path(args.embeddings).suffix.lower() in (".parquet", ".pq")
    columns = {name: value for name in ("label_column", "group_column", "embedding_column")
               if (value := getattr(args, name)) is not None}
    if parquet and args.labels:
        parser.error("--labels is not used with a Parquet file, which holds its own labels; see --label-column")
    if columns and not parquet:
        parser.error("--label-column, --group-column and --embedding-column need a .parquet file in --embeddings")
    if not parquet and bool(args.embeddings) != bool(args.labels):
        parser.error("--embeddings and --labels must be used together, unless the embeddings are a .parquet file")
    if args.embeddings and args.words:
        parser.error("--words cannot be combined with --embeddings; the names come with the embeddings")

    if parquet:
        model = args.model or Path(args.embeddings).stem
        words, group, groups, E = load_parquet(args.embeddings, **columns)
    elif args.embeddings:
        model = args.model or Path(args.embeddings).stem
        words, group, groups = load_labels(args.labels)
        E = load_embeddings(args.embeddings, len(words))
    else:
        model = args.model or DEFAULT_MODEL
        words, group, groups = load_groups(args.words or "words.json")
        E = embed_words(words, model)
    method = args.layout
    if method == "auto":
        method = "tsne" if len(E) <= TSNE_MAX_POINTS else "umap"
    # One search serves both the page and UMAP, which may want more neighbours than the page shows.
    wanted = max(args.k, min(UMAP_NEIGHBORS - 1, len(E) - 1)) if method == "umap" else args.k
    all_idx, all_sim = nearest_neighbors(E, wanted)
    nn_idx, nn_sim = all_idx[:, :args.k], all_sim[:, :args.k]
    pca, pca_variance = layout_pca(E)
    near = layout_tsne(E) if method == "tsne" else layout_umap(E, all_idx, all_sim)
    payload = build_payload(model=model, words=words, group=group, groups=groups,
                            E=E, near=near, method=method, pca=pca, nn_idx=nn_idx, nn_sim=nn_sim)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    report(payload, E, pca_variance, nn_idx, nn_sim)


if __name__ == "__main__":
    main()
