"""Tests for the pure parts of embed.py. They use synthetic vectors, so no model download is needed."""
import json

import numpy as np
import pytest

import embed


def unit_rows(n, d, seed=0):
    X = np.random.default_rng(seed).normal(size=(n, d))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def write(tmp_path, obj):
    p = tmp_path / "words.json"
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def test_load_groups_flattens_in_order(tmp_path):
    words, group, groups = embed.load_groups(write(tmp_path, {"A": ["x", "black hole"], "B": ["y"]}))
    assert words == ["x", "black hole", "y"]
    assert group == [0, 0, 1]
    assert groups == [embed.Group("A"), embed.Group("B")]


def test_load_groups_reads_color_and_mixed(tmp_path):
    spec = {"A": {"words": ["x"], "color": "#1A2b3c"}, "B": {"words": ["y"], "mixed": True}}
    _, _, groups = embed.load_groups(write(tmp_path, spec))
    assert groups == [embed.Group("A", color="#1A2b3c"), embed.Group("B", mixed=True)]


@pytest.mark.parametrize("bad", [
    {}, [], {"A": "x y"}, {"A": [""]}, {"A": []}, {"A": ["x"], "B": ["x"]},
    {"A": {"words": ["x"], "color": "red"}}, {"A": {"words": ["x"], "mixed": "yes"}},
    {"A": {"words": ["x"], "colour": "#000000"}}, {"A": {"color": "#000000"}},
])
def test_load_groups_rejects_bad_input(tmp_path, bad):
    with pytest.raises(ValueError):
        embed.load_groups(write(tmp_path, bad))


def test_repo_words_file_is_valid():
    words, group, groups = embed.load_groups("words.json")
    assert len(words) == len(group) > 0
    assert max(group) == len(groups) - 1


def test_nearest_neighbors_excludes_self_and_sorts_by_similarity():
    E = np.array([[1, 0], [0.9, 0.1], [0, 1], [-1, 0]], dtype=float)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    idx, sim = embed.nearest_neighbors(E, 2)
    assert idx[0].tolist() == [1, 2]
    assert all(i not in row for i, row in enumerate(idx.tolist()))
    assert (np.diff(sim, axis=1) <= 0).all()
    assert sim[0, 0] == pytest.approx(E[0] @ E[1])


@pytest.mark.parametrize("k", [0, 4])
def test_nearest_neighbors_rejects_bad_k(k):
    with pytest.raises(ValueError):
        embed.nearest_neighbors(unit_rows(4, 3), k)


def test_fit_to_scene_centres_and_scales():
    X = embed.fit_to_scene(np.random.default_rng(1).normal(size=(200, 3)) * 7 + 100)
    assert np.allclose(X.mean(0), 0)
    assert np.percentile(np.linalg.norm(X, axis=1), 95) == pytest.approx(embed.LAYOUT_RADIUS)


def test_neighbors_kept_is_one_for_a_faithful_layout_and_low_for_a_shuffled_one():
    X = unit_rows(60, 3)
    idx, _ = embed.nearest_neighbors(X, 5)  # on unit vectors, cosine and Euclidean order agree
    assert embed.neighbors_kept(X, idx) == pytest.approx(1.0)
    assert embed.neighbors_kept(np.random.default_rng(2).permutation(X), idx) < 0.5


def test_build_payload_shape_matches_what_the_page_reads():
    n, k = 40, 4
    E = unit_rows(n, 16)
    idx, sim = embed.nearest_neighbors(E, k)
    pca, _ = embed.layout_pca(E)
    payload = embed.build_payload(model="org/some-model", words=[f"w{i}" for i in range(n)],
                                  group=[i % 2 for i in range(n)],
                                  groups=[embed.Group("a", color="#112233"), embed.Group("b", mixed=True)],
                                  E=E, tsne=pca, pca=pca, nn_idx=idx, nn_sim=sim)
    json.dumps(payload)  # must be serialisable
    assert payload["model"] == "some-model" and payload["dims"] == 16
    assert len(payload["tsne"]) == len(payload["pca"]) == len(payload["nn"]) == n
    assert all(len(p) == 3 for p in payload["tsne"])
    assert all(len(row) == k and isinstance(row[0][0], int) for row in payload["nn"])
    assert set(payload["kept"]) == {"tsne", "pca"}
    assert payload["groups"] == ["a", "b"]
    assert payload["colors"] == ["#112233", None]
    assert payload["mixed"] == [False, True]
