# Training module: how machines read the news

Five short lessons on embeddings for people who code in Python, using 2,000 real Guardian headlines.
Each lesson on the 3D page has a notebook in which you build what the page shows.

| Lesson | Notebook |
|---|---|
| 1. Text to numbers | `notebooks/01_text_to_numbers.ipynb` |
| 2. Similarity | `notebooks/02_similarity.ipynb` |
| 3. Keywords vs. meaning | `notebooks/03_keywords_vs_meaning.ipynb` |
| 4. Finding topics | `notebooks/04_finding_topics.ipynb` |
| 5. When it goes wrong | `notebooks/05_when_it_goes_wrong.ipynb` |

## Set up

The headlines aren't in this repository, so create them first. From the repository's root:

```
pip install -r training/requirements.txt
python training/prepare_data.py
python training/compute_news.py
python training/build_lessons.py
```

`prepare_data.py` downloads about 550 MB the first time. Then open `training/lessons.html` in a
browser (it needs internet access for three.js), and start the notebooks with
`jupyter lab training/notebooks`.

## Data and rights

The headlines come from the `Stefan171/TheGuardian-Articles` dataset on Hugging Face, which was
scraped from theguardian.com. The rights to republish them have not been checked, so
`training/data/` and `training/lessons.html` are ignored by Git. **`lessons.html` contains the
headlines**, so check the rights before you host or share it. Article text is never kept.

## Tests

```
pytest training/tests
```

Tests that need the headlines or the model are skipped when those are missing, as they are in CI.
Lesson 1 uses the repository's word map, and a test fails if a word the lesson mentions is removed.
