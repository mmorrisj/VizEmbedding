# Training module: how machines read the news

Five short lessons on embeddings for people who code in Python, using 2,000 real Wikinews headlines.
Each lesson on the 3D page has a notebook in which you build what the page shows.

| Lesson | Notebook |
|---|---|
| 1. Text to numbers | `notebooks/01_text_to_numbers.ipynb` |
| 2. Similarity | `notebooks/02_similarity.ipynb` |
| 3. Keywords vs. meaning | `notebooks/03_keywords_vs_meaning.ipynb` |
| 4. Finding topics | `notebooks/04_finding_topics.ipynb` |
| 5. When it goes wrong | `notebooks/05_when_it_goes_wrong.ipynb` |

## Take the lessons

Open <https://mmorrisj.github.io/VizEmbedding/lessons/>. For the notebooks, run these from the
repository's root:

```
pip install -r training/requirements.txt
jupyter lab training/notebooks
```

To look around freely, open the map of all the headlines at
<https://mmorrisj.github.io/VizEmbedding/news/>. It can be searched by text or by meaning.

To build the page yourself, run `python training/build_lessons.py` and open `training/lessons.html`.
It needs internet access, because three.js loads from a CDN.

## Data and credit

`data/headlines.csv` holds 2,000 headlines by [Wikinews](https://en.wikinews.org/) contributors, 250
from each of eight sections. They were picked at random from articles filed under exactly one of
those sections, and some section names were shortened. Each row has the link to its article and its
license, following [Wikinews's copyright page](https://en.wikinews.org/wiki/Wikinews:Copyright):

| Published | License |
|---|---|
| Before September 25, 2005 | Public domain |
| Up to December 16, 2024 | [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/) |
| After that | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

If you reuse the headlines, keep the credit to Wikinews and the links. No article text is included.

Headlines about sexual violence, harm to children, murder, suicide and graphic violence are left out
by `prepare_data.py`, using a word list (`HARSH`) and titles picked by hand (`HARSH_TITLES`). Some may
still slip through, and everyday reports of war, disasters, crime and deaths stay in, so read through
the headlines if your learners are young.

## Change the data

```
python training/prepare_data.py     # collects new headlines; slow, to respect Wikinews's rate limits
python training/compute_news.py     # embeddings, neighbors, layouts and groups
python training/build_lessons.py    # the page
python training/news_map.py         # the map of all the headlines
```

Run `compute_news.py` again if the word map in the root `data.json` changes, because lesson 1 uses it.

## Tests

```
pytest training/tests
```

The notebooks are only run when the model's packages are installed, so CI skips them. A test fails if
the saved lesson data or news map no longer matches the headlines or the word map.
