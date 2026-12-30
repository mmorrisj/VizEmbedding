"""Compute everything the lesson page shows -> training/data/news.json and words.json."""
import json
from pathlib import Path

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
K = 8
DATA = Path(__file__).parent / "data"
WORD_MAP = Path(__file__).parent.parent / "data.json"  # the repository's word map, used in lesson 1
WORD_KEYS = ("model", "dims", "groups", "words", "group", "tsne", "nn")
LESSON_WORDS = {"python", "programming", "jaguar", "turkey", "bat", "battery"}
SHOWN = 48  # numbers of each word's vector shown in lesson 1


def neighbors(X, k=K):
    """Indices and cosine scores of each row's k nearest rows (X must be unit length)."""
    S = np.asarray(X @ X.T)
    np.fill_diagonal(S, -np.inf)
    idx = np.argsort(-S, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(S, idx, axis=1)


def kept(X3, idx):
    """Average share of each row's true neighbors that are still nearest in the 3D layout."""
    k = idx.shape[1]
    near = np.array([np.argsort(np.where(np.arange(len(X3)) == i, np.inf,
                     ((X3 - p) ** 2).sum(1)))[:k] for i, p in enumerate(X3)])
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(near, idx)]))


def layout(X):
    from sklearn.manifold import TSNE
    P = TSNE(3, metric="cosine", init="pca", perplexity=30, random_state=0).fit_transform(X)
    P = P - P.mean(0)
    return P * (50 / np.percentile(np.linalg.norm(P, axis=1), 95))


def lesson_words(word_map, model):
    """The parts of the word map lesson 1 needs, plus the first numbers of each word's vector."""
    missing = LESSON_WORDS - set(word_map["words"])
    if missing:
        raise ValueError(f"lesson 1 talks about words that are not on the map: {', '.join(sorted(missing))}")
    out = {key: word_map[key] for key in WORD_KEYS}
    out["mixed"] = word_map.get("mixed") or [False] * len(word_map["groups"])
    out["vec"] = model.encode(word_map["words"], normalize_embeddings=True)[:, :SHOWN].round(3).tolist()
    return out


def save(name, data):
    (DATA / name).write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


def main():
    import pandas as pd
    from joblib import Parallel, delayed
    from scipy.optimize import linear_sum_assignment
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import adjusted_rand_score

    df = pd.read_csv(DATA / "headlines.csv")
    names = sorted(df.section.unique())
    sec = df.section.map(names.index).to_numpy()
    model = SentenceTransformer(MODEL, device="cpu")
    save("words.json", lesson_words(json.loads(WORD_MAP.read_text(encoding="utf-8")), model))
    E = model.encode(df.title.tolist(), normalize_embeddings=True)
    vec = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True)
    T = vec.fit_transform(df.title).toarray()
    P, Q = Parallel(n_jobs=2)(delayed(layout)(X) for X in (E, T))

    out = dict(sections=names, titles=df.title.tolist(), section=sec.tolist(),
               dates=df.date.tolist(), urls=df.url.tolist(), licenses=df.license.tolist(), stats={})
    for name, X, X3 in (("meaning", E, P), ("keywords", T, Q)):
        idx, score = neighbors(X)
        same = (sec[idx] == sec[:, None]) & (score > 0)
        out[name] = dict(pos=X3.round(2).tolist(),
                         nn=[[[int(j), round(float(s), 3)] for j, s in zip(a, b) if s > 0]
                             for a, b in zip(idx, score)])
        out["stats"][name] = dict(
            same=round(float(same.mean()), 3), kept=round(kept(X3, idx), 3),
            alone=int((score[:, 0] <= 0).sum()),
            by_section=[round(float(same[sec == s].mean()), 3) for s in range(len(names))])
        if name == "meaning":
            agree = (sec[idx] == sec[:, None]).sum(1)
            out["misplaced"] = [int(i) for i in np.where(agree == 0)[0]]

    km = KMeans(len(names), n_init=10, random_state=0).fit_predict(E)
    table = np.array([[int(((km == c) & (sec == s)).sum()) for s in range(len(names))]
                      for c in range(len(names))])
    rows, cols = linear_sum_assignment(-table)   # give each group its best-matching color
    relabel = dict(zip(rows.tolist(), cols.tolist()))
    g = np.array([relabel[c] for c in km])
    vocab = np.array(vec.get_feature_names_out())
    out["group"] = g.tolist()
    out["groups"] = [dict(size=int((g == c).sum()),
                          terms=vocab[np.argsort(-(T[g == c].mean(0) - T[g != c].mean(0)))[:4]].tolist(),
                          mix=[int(((g == c) & (sec == s)).sum()) for s in range(len(names))])
                     for c in range(len(names))]
    out["stats"]["ari"] = round(float(adjusted_rand_score(sec, g)), 3)
    save("news.json", out)
    print(json.dumps(out["stats"]), "misplaced", len(out["misplaced"]))
    for c in out["groups"]:
        print(c["size"], c["terms"], dict(zip(names, c["mix"])))


if __name__ == "__main__":
    main()
