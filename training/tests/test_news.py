import json
from pathlib import Path
import numpy as np
import pytest
from compute_news import SHOWN, WORD_MAP, kept, lesson_words, neighbors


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


SAVED = Path(__file__).parent.parent / "data/news.json"


@pytest.mark.skipif(not SAVED.exists(), reason="run training/compute_news.py first")
def test_saved_news():
    d = json.loads(SAVED.read_text(encoding="utf-8"))
    n = len(d["titles"])
    assert n == 2000
    for m in ("meaning", "keywords"):
        assert np.isfinite(d[m]["pos"]).all() and np.shape(d[m]["pos"]) == (n, 3)
        assert all(i != j and s > 0 for i, nn in enumerate(d[m]["nn"]) for j, s in nn)
    assert sum(g["size"] for g in d["groups"]) == n
