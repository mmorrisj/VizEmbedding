# News embedding training module: design

**Why:** teach NLP embeddings to people who code in Python, using real news they can explore.

**What:** a guided page (`training/lessons.html`) with five lessons around a 3D map, plus one notebook
per lesson in which learners compute what the map shows.

1. Text to numbers: what an embedding is, on the 278-word map
2. Similarity: guess a headline's nearest neighbor, then reveal it
3. Keywords vs. meaning: the same headlines under TF-IDF and embeddings
4. Finding topics: k-means groups compared with Wikinews's own sections
5. When it goes wrong: misplaced headlines, and what 384 -> 3 dimensions loses

Each lesson has a short explanation, one thing to do on the map and a check question.

**Data:** 2,000 Wikinews headlines, 250 from each of 8 sections. This replaced a scraped Guardian
dataset on 2026-12-30, because Wikinews licenses its own articles for reuse.

**Constraints:** only headline, section, date, link and license are stored, never article text.
Each headline shows its source and license. Nothing shown may be simulated.

**Non-goals:** live news feeds, accounts, saved progress, training a model.

**Approaches considered:** a page plus notebooks (chosen: explore, then build it yourself);
notebooks only (loses the guided 3D exploration); a Streamlit app (needs a running server).
