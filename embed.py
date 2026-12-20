"""Embed words with a local model, lay them out in 3D, write data.json."""
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
K = 8
GROUPS = {
"Animals": "dog cat horse cow pig sheep goat wolf fox bear lion tiger elephant giraffe zebra monkey gorilla rabbit squirrel deer whale dolphin shark salmon eagle owl penguin parrot snake lizard frog turtle spider bee butterfly ant",
"Food": "bread cheese butter pizza pasta rice soup salad sandwich burger steak chicken bacon sausage egg banana strawberry grape lemon mango potato tomato carrot onion garlic chocolate cake cookie honey coffee tea wine beer juice sugar salt",
"Places": "Paris London Tokyo Berlin Rome Madrid Cairo Sydney Moscow Beijing Mumbai Chicago Toronto France Germany Japan Italy Spain Egypt Australia Russia China India Canada Brazil Mexico Kenya Norway Greece Argentina",
"Emotions": "happiness sadness anger fear joy love hate jealousy pride shame guilt hope despair anxiety calm excitement boredom loneliness gratitude surprise disgust grief envy nostalgia delight frustration relief confidence embarrassment curiosity",
"Technology": "computer laptop keyboard software algorithm database internet website server code programming robot smartphone battery processor encryption network cloud|computing machine|learning neural|network artificial|intelligence app email browser hacker data compiler operating|system graphics|card chatbot",
"Space & nature": "sun moon star planet galaxy comet asteroid Mars Jupiter Saturn black|hole telescope astronaut rocket satellite mountain river ocean forest desert volcano earthquake hurricane rain snow thunder lightning cloud island waterfall",
"Music & art": "guitar piano violin drums trumpet flute cello saxophone song melody rhythm orchestra concert opera jazz rock|music hip|hop painting sculpture poetry novel theatre ballet photography cinema singer composer painter actor dancer",
"Body & health": "heart brain lung liver kidney stomach bone muscle skin blood eye ear nose hand foot doctor nurse hospital surgery medicine vaccine virus bacteria fever cough headache cancer diabetes allergy exercise sleep diet",
"Double meanings": "bat crane mouse apple jaguar python mercury java turkey orange seal bass bark bank shell organ cell date pitch palm nail spring mint chip",
}
words, group = [], []
for gi, (g, s) in enumerate(GROUPS.items()):
    for w in s.split():
        words.append(w.replace("|", " ")); group.append(gi)
assert len(set(words)) == len(words), "duplicate words"
E = SentenceTransformer(MODEL, device="cpu").encode(words, normalize_embeddings=True)
S = E @ E.T
np.fill_diagonal(S, -1)
nn = np.argsort(-S, axis=1)[:, :K]

def fit(X):
    X = X - X.mean(0)
    return X * (50 / np.percentile(np.linalg.norm(X, axis=1), 95))

pca = PCA(3, random_state=0)
P = pca.fit_transform(E)
T = TSNE(3, metric="cosine", init="pca", perplexity=18, random_state=7).fit_transform(E)

def kept(X):
    D = np.linalg.norm(X[:, None] - X[None], axis=2); np.fill_diagonal(D, np.inf)
    near = np.argsort(D, axis=1)[:, :K]
    return float(np.mean([len(set(a) & set(b)) / K for a, b in zip(near, nn)]))

g = np.array(group)
out = dict(model="all-MiniLM-L6-v2", dims=int(E.shape[1]), groups=list(GROUPS),
  words=words, group=group,
  tsne=fit(T).round(2).tolist(), pca=fit(P).round(2).tolist(),
  kept=dict(tsne=round(kept(T), 3), pca=round(kept(P), 3)),
  nn=[[[int(j), round(float(S[i, j]), 3)] for j in nn[i]] for i in range(len(words))])
json.dump(out, open("data.json", "w"), separators=(",", ":"))
print(len(words), "words", E.shape, "pca var", pca.explained_variance_ratio_.sum().round(3), "kept", out["kept"])
print("top neighbour in same group:", (g[nn[:, 0]] == g)[g < 8].mean().round(3))
for w in ["bat","python","apple","mercury","jaguar","turkey"]:
    i = words.index(w); print(w, [(words[j], round(float(S[i,j]),2)) for j in nn[i][:5]])
