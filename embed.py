"""Embed words with a local model, lay them out in 3D, write data.json.

Usage: python embed.py [--words words.json] [--out data.json] [--model NAME] [--k 8]
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_K = 8
LAYOUT_RADIUS = 50  # scene units that the 95th-percentile point sits from the origin
TSNE_PERPLEXITY = 18
TSNE_SEED = 7
GROUP_KEYS = {"words", "color", "mixed"}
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
    duplicates = sorted({w for w in words if words.count(w) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate words: {', '.join(duplicates)}")
    return words, group, groups


def embed_words(words: list[str], model: str = DEFAULT_MODEL) -> np.ndarray:
    """Return unit-length embeddings, one row per word."""
    from sentence_transformers import SentenceTransformer  # heavy import, only needed here

    return SentenceTransformer(model, device="cpu").encode(words, normalize_embeddings=True)


def nearest_neighbors(E: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (indices, cosine similarities) of each row's k nearest other rows.

    Builds the full N x N similarity matrix, so memory grows with N squared.
    """
    if not 0 < k < len(E):
        raise ValueError(f"k must be between 1 and {len(E) - 1}, got {k}")
    S = E @ E.T
    np.fill_diagonal(S, -1)
    idx = np.argsort(-S, axis=1)[:, :k]
    return idx, np.take_along_axis(S, idx, axis=1)


def layout_pca(E: np.ndarray) -> tuple[np.ndarray, float]:
    """Project to 3D with PCA. Returns (coordinates, fraction of variance explained)."""
    pca = PCA(3, random_state=0)
    return pca.fit_transform(E), float(pca.explained_variance_ratio_.sum())


def layout_tsne(E: np.ndarray) -> np.ndarray:
    """Project to 3D with t-SNE on cosine distance."""
    tsne = TSNE(3, metric="cosine", init="pca", perplexity=TSNE_PERPLEXITY, random_state=TSNE_SEED)
    return tsne.fit_transform(E)


def fit_to_scene(X: np.ndarray) -> np.ndarray:
    """Centre a layout and scale it so 95% of points lie within LAYOUT_RADIUS of the origin."""
    X = X - X.mean(0)
    return X * (LAYOUT_RADIUS / np.percentile(np.linalg.norm(X, axis=1), 95))


def neighbors_kept(X: np.ndarray, nn_idx: np.ndarray) -> float:
    """Mean fraction of each point's true nearest neighbours that are also nearest in layout X."""
    k = nn_idx.shape[1]
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    np.fill_diagonal(D, np.inf)
    near = np.argsort(D, axis=1)[:, :k]
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(near, nn_idx)]))


def build_payload(
    *,
    model: str,
    words: list[str],
    group: list[int],
    groups: list[Group],
    E: np.ndarray,
    tsne: np.ndarray,
    pca: np.ndarray,
    nn_idx: np.ndarray,
    nn_sim: np.ndarray,
) -> dict:
    """Assemble the JSON-serialisable structure that template.html reads."""
    return dict(
        model=model.split("/")[-1],
        dims=int(E.shape[1]),
        groups=[g.name for g in groups],
        words=words,
        group=group,
        tsne=fit_to_scene(tsne).round(2).tolist(),
        pca=fit_to_scene(pca).round(2).tolist(),
        kept=dict(tsne=round(neighbors_kept(tsne, nn_idx), 3), pca=round(neighbors_kept(pca, nn_idx), 3)),
        nn=[[[int(j), round(float(s), 3)] for j, s in zip(row_i, row_s)] for row_i, row_s in zip(nn_idx, nn_sim)],
        colors=[g.color for g in groups],
        mixed=[g.mixed for g in groups],
    )


def report(payload: dict, E: np.ndarray, pca_variance: float, nn_idx: np.ndarray, nn_sim: np.ndarray) -> None:
    """Print a short sanity summary; words in mixed groups are listed with their neighbours."""
    words, g = payload["words"], np.array(payload["group"])
    print(len(words), "words", E.shape, "pca var", round(pca_variance, 3), "kept", payload["kept"])
    labelled = ~np.array(payload["mixed"])[g]
    if labelled.any():
        print("top neighbour in same group:", (g[nn_idx[:, 0]] == g)[labelled].mean().round(3))
    for i in np.flatnonzero(~labelled)[:6]:
        print(words[i], [(words[j], round(float(s), 2)) for j, s in zip(nn_idx[i][:5], nn_sim[i][:5])])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--words", default="words.json", help="JSON file mapping group names to word lists")
    parser.add_argument("--out", default="data.json", help="where to write the page data")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="sentence-transformers model name")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="nearest neighbours to store per word")
    args = parser.parse_args(argv)

    words, group, groups = load_groups(args.words)
    E = embed_words(words, args.model)
    nn_idx, nn_sim = nearest_neighbors(E, args.k)
    pca, pca_variance = layout_pca(E)
    tsne = layout_tsne(E)
    payload = build_payload(model=args.model, words=words, group=group, groups=groups,
                            E=E, tsne=tsne, pca=pca, nn_idx=nn_idx, nn_sim=nn_sim)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    report(payload, E, pca_variance, nn_idx, nn_sim)


if __name__ == "__main__":
    main()
