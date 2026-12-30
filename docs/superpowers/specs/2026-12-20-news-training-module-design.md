# News embedding training module: design

**Why:** teach NLP embeddings to people who code in Python, using real news they can explore.

**What:** a guided page (`training/lessons.html`) with five lessons around a 3D map, plus one notebook
per lesson in which learners compute what the map shows.

1. Text to numbers: what an embedding is, on the 278-word map
2. Similarity: guess a headline's nearest neighbor, then reveal it
3. Keywords vs. meaning: the same headlines under TF-IDF and embeddings
4. Finding topics: k-means groups compared with the Guardian's sections
5. When it goes wrong: misplaced headlines, and what 384 -> 3 dimensions loses

Each lesson has a short explanation, one thing to do on the map and a check question.

**Data:** 2,000 Guardian headlines, 250 from each of 8 sections, from the locally cached
`Stefan171/TheGuardian-Articles`. Trailing "| byline" is stripped because it gives Opinion away.

**Constraints:** this repo is public and the rights to republish the headlines have not been
checked, so the headlines and the built page are generated locally and ignored by Git. Article
text is never kept. Nothing shown may be simulated.

**Non-goals:** live news feeds, accounts, saved progress, training a model.

**Approaches considered:** a page plus notebooks (chosen: explore, then build it yourself);
notebooks only (loses the guided 3D exploration); a Streamlit app (needs a running server).
