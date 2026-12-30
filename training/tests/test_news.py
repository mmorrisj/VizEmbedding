import csv
import json
from pathlib import Path
import numpy as np
import pytest
from compute_news import SHOWN, WORD_KEYS, WORD_MAP, kept, lesson_words, neighbors


def test_neighbors_exclude_self_and_sort():
    X = np.array([[1, 0], [.8, .6], [0, 1]], float)
    idx, score = neighbors(X, 2)
    assert idx.tolist() == [[1, 2], [0, 2], [1, 0]]
    assert np.allclose(score[0], [.8, 0])


def test_kept_is_one_when_layout_preserves_neighbors():
    X3 = np.array([[0, 0, 0], [1, 0, 0], [9, 0, 0], [10, 0, 0]], float)
    good = np.array([[1], [0], [3], [2]])
    assert kept(X3, good) == 1
    assert kept(X3, good[::-1]) == 0


class FakeModel:
    def encode(self, texts, **_):
        return np.ones((len(texts), 384))


def test_lesson_words_uses_the_current_word_map():
    """Fails if words.json or data.json changes in a way that breaks lesson 1."""
    word_map = json.loads(WORD_MAP.read_text(encoding="utf-8"))
    out = lesson_words(word_map, FakeModel())
    assert len(out["mixed"]) == len(out["groups"])
    assert np.shape(out["vec"]) == (len(word_map["words"]), SHOWN)


def test_lesson_words_reports_missing_words():
    with pytest.raises(ValueError, match="python"):
        lesson_words({"words": ["cat"]}, FakeModel())


DATA = Path(__file__).parent.parent / "data"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_saved_data_is_current():
    """If this fails, run training/compute_news.py."""
    news, words, word_map = load(DATA / "news.json"), load(DATA / "words.json"), load(WORD_MAP)
    with open(DATA / "headlines.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert news["titles"] == [r["title"] for r in rows]
    assert [news["sections"][s] for s in news["section"]] == [r["section"] for r in rows]
    for ours, column in (("dates", "date"), ("urls", "url"), ("licenses", "license")):
        assert news[ours] == [r[column] for r in rows]
    assert {k: words[k] for k in WORD_KEYS} == {k: word_map[k] for k in WORD_KEYS}


def test_saved_news():
    d = load(DATA / "news.json")
    n = len(d["titles"])
    assert n == 2000
    for m in ("meaning", "keywords"):
        assert np.isfinite(d[m]["pos"]).all() and np.shape(d[m]["pos"]) == (n, 3)
        assert all(i != j and s > 0 for i, nn in enumerate(d[m]["nn"]) for j, s in nn)
    assert sum(g["size"] for g in d["groups"]) == n
    assert sum("dies" in g["terms"] for g in d["groups"]) == 1   # lesson 4's question is about this group
