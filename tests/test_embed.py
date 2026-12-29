"""Tests for the pure parts of embed.py. They use synthetic vectors, so no model download is needed."""
import base64
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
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
                                  E=E, near=pca, method="umap", pca=pca, nn_idx=idx, nn_sim=sim)
    json.dumps(payload)  # must be serialisable
    assert payload["model"] == "some-model" and payload["dims"] == 16
    assert len(payload["tsne"]) == len(payload["pca"]) == len(payload["nn"]) == n
    assert all(len(p) == 3 for p in payload["tsne"])
    assert all(len(row) == k and isinstance(row[0][0], int) for row in payload["nn"])
    assert set(payload["kept"]) == {"tsne", "pca"}
    assert payload["groups"] == ["a", "b"]
    assert payload["colors"] == ["#112233", None]
    assert payload["mixed"] == [False, True]
    assert payload["method"] == "umap"


def write_csv(tmp_path, text, encoding="utf-8"):
    p = tmp_path / "labels.csv"
    p.write_text(text, encoding=encoding)
    return p


def write_npy(tmp_path, array):
    p = tmp_path / "vectors.npy"
    np.save(p, array)
    return p


def test_load_labels_numbers_groups_by_first_appearance(tmp_path):
    p = write_csv(tmp_path, 'label,group\n"a, quoted",B\nx,A\nx,B\ny,\n', encoding="utf-8-sig")
    labels, group, groups = embed.load_labels(p)
    assert labels == ["a, quoted", "x", "x", "y"]
    assert group == [0, 1, 0, 2]
    assert groups == [embed.Group("B"), embed.Group("A"), embed.Group("Ungrouped", mixed=True)]


def test_load_labels_group_column_is_optional(tmp_path):
    labels, group, groups = embed.load_labels(write_csv(tmp_path, "id,label\n1,x\n2,y\n"))
    assert (labels, group, groups) == (["x", "y"], [0, 0], [embed.Group("Ungrouped", mixed=True)])


@pytest.mark.parametrize("text", ["", "name,group\nx,A\n", "label,group\n ,A\n"])
def test_load_labels_rejects_bad_input(tmp_path, text):
    with pytest.raises(ValueError):
        embed.load_labels(write_csv(tmp_path, text))


def test_load_embeddings_normalizes_rows(tmp_path):
    E = embed.load_embeddings(write_npy(tmp_path, np.array([[3, 4, 0], [0, 0, 2]])), 2)
    assert E.dtype == np.float32
    assert np.allclose(E, [[0.6, 0.8, 0], [0, 0, 1]])


def test_load_embeddings_leaves_unit_rows_untouched(tmp_path):
    X = unit_rows(20, 8).astype(np.float32)
    assert np.array_equal(embed.load_embeddings(write_npy(tmp_path, X), 20), X)


@pytest.mark.parametrize("array, message", [
    (np.ones(3), "2D"),
    (np.ones((2, 4), dtype=complex), "real numbers"),
    (np.ones((3, 4)), "3 rows but there are 2 labels"),
    (np.ones((2, 2)), "at least 3 dimensions"),
    (np.array([[1, 1, 1], [0, 0, 0]]), "row 1"),
    (np.array([[1, np.nan, 1], [1, 1, 1]]), "row 0"),
    (np.array([[1, 2, 3], ["a", 5, 6]], dtype=object), "allow_pickle"),
])
def test_load_embeddings_rejects_bad_input(tmp_path, array, message):
    with pytest.raises(ValueError, match=message):
        embed.load_embeddings(write_npy(tmp_path, array), 2)


def test_main_maps_precomputed_embeddings_without_a_model(tmp_path, monkeypatch):
    monkeypatch.setattr(embed, "embed_words", lambda *a: pytest.fail("the model must not be used"))
    n = 12  # fewer points than the default t-SNE perplexity
    vectors = write_npy(tmp_path, unit_rows(n, 5) * 7)
    labels = write_csv(tmp_path, "label,group\n" + "".join(f"item {i},g{i % 2}\n" for i in range(n)))
    out = tmp_path / "out.json"
    embed.main(["--embeddings", str(vectors), "--labels", str(labels), "--out", str(out), "--k", "3"])
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert (payload["model"], payload["dims"], payload["groups"]) == ("vectors", 5, ["g0", "g1"])
    assert payload["words"][0] == "item 0"
    assert len(payload["nn"]) == len(payload["tsne"]) == n and len(payload["nn"][0]) == 3
    assert np.isfinite(payload["tsne"]).all()


@pytest.mark.parametrize("argv", [
    ["--embeddings", "v.npy"], ["--labels", "l.csv"],
    ["--embeddings", "v.npy", "--labels", "l.csv", "--words", "words.json"],
    ["--embeddings", "v.parquet", "--labels", "l.csv"], ["--embeddings", "v.parquet", "--words", "words.json"],
    ["--embeddings", "v.npy", "--labels", "l.csv", "--label-column", "title"], ["--label-column", "title"],
    ["--embeddings", "a.npy", "b.npy", "--labels", "l.csv"], ["--embeddings", "a.parquet", "b.npy"],
])
def test_main_rejects_incomplete_or_conflicting_options(argv):
    with pytest.raises(SystemExit):
        embed.main(argv)


@pytest.mark.parametrize("block", [1, 7, 60, 1000])
def test_nearest_neighbors_matches_a_full_sort_for_any_block_size(block):
    E = unit_rows(60, 5)
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    idx, sim = embed.nearest_neighbors(E, 6, block=block)
    assert np.array_equal(idx, np.argsort(-S, axis=1)[:, :6])
    assert np.allclose(sim, np.take_along_axis(S, idx, axis=1))


def test_nearest_neighbors_never_returns_self_among_duplicates():
    idx, _ = embed.nearest_neighbors(np.tile(unit_rows(1, 4), (5, 1)), 4)
    assert all(sorted([i, *row]) == list(range(5)) for i, row in enumerate(idx.tolist()))


def test_neighbors_kept_matches_brute_force():
    X = np.random.default_rng(3).normal(size=(80, 3))
    idx, _ = embed.nearest_neighbors(unit_rows(80, 9), 5)
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    np.fill_diagonal(D, np.inf)
    near = np.argsort(D, axis=1)[:, :5]
    expected = np.mean([len(set(a) & set(b)) / 5 for a, b in zip(near, idx)])
    assert embed.neighbors_kept(X, idx) == pytest.approx(expected)


def run_main(tmp_path, n, *options):
    vectors = write_npy(tmp_path, unit_rows(n, 6))
    labels = write_csv(tmp_path, "label\n" + "".join(f"item {i}\n" for i in range(n)))
    out = tmp_path / "out.json"
    embed.main(["--embeddings", str(vectors), "--labels", str(labels), "--out", str(out), "--k", "4", *options])
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.mark.parametrize("n", [8, 60])  # fewer and more points than UMAP's neighbour count
def test_umap_layout_is_finite_and_reproducible(tmp_path, n):
    payload = run_main(tmp_path, n, "--layout", "umap")
    assert payload["method"] == "umap" and len(payload["nn"][0]) == 4
    assert np.array(payload["tsne"]).shape == (n, 3) and np.isfinite(payload["tsne"]).all()
    assert run_main(tmp_path, n, "--layout", "umap") == payload


def test_auto_layout_switches_to_umap_above_the_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(embed, "TSNE_MAX_POINTS", 20)
    monkeypatch.setattr(embed, "layout_umap", lambda E, idx, sim: E[:, :3])
    assert run_main(tmp_path, 20)["method"] == "tsne"
    assert run_main(tmp_path, 21)["method"] == "umap"


def write_parquet(tmp_path, columns, **options):
    p = tmp_path / "items.parquet"
    pq.write_table(pa.table(columns), p, **options)
    return p


@pytest.mark.parametrize("kind", [
    pa.list_(pa.float32()), pa.list_(pa.float64()), pa.large_list(pa.float32()), pa.list_(pa.float32(), 4),
])
def test_load_parquet_reads_every_list_type_across_row_groups(tmp_path, kind):
    E = unit_rows(10, 4).astype(np.float32)
    path = write_parquet(tmp_path, {
        "label": [f"item {i}" for i in range(10)],
        "group": pa.array(["b", None, "a", "b", " "] * 2).dictionary_encode(),
        "embedding": pa.array(E.tolist(), kind),
        "ignored": list(range(10)),
    }, row_group_size=3)
    labels, group, groups, loaded = embed.load_parquet([path])
    assert labels[:2] == ["item 0", "item 1"] and group == [0, 1, 2, 0, 1] * 2
    assert groups == [embed.Group("b"), embed.Group("Ungrouped", mixed=True), embed.Group("a")]
    assert loaded.dtype == np.float32 and np.array_equal(loaded, E)


def test_load_parquet_uses_the_named_columns(tmp_path):
    path = write_parquet(tmp_path, {"id": [7, 8], "team": ["x", "y"], "group": ["no", "no"], "vec": [[3, 0, 4], [0, 2, 0]]})
    labels, group, groups, E = embed.load_parquet([path], "id", "team", "vec")
    assert labels == ["7", "8"] and [g.name for g in groups] == ["x", "y"]
    assert np.allclose(E, [[0.6, 0, 0.8], [0, 1, 0]])


def test_load_parquet_without_groups(tmp_path):
    path = write_parquet(tmp_path, {"label": ["a", "b"], "embedding": [[1.0, 0, 0], [0, 1.0, 0]]})
    assert embed.load_parquet([path])[1:3] == ([0, 0], [embed.Group("Ungrouped", mixed=True)])
    with pytest.raises(ValueError, match="no column named team"):
        embed.load_parquet([path], group_column="team")


@pytest.mark.parametrize("columns, message", [
    ({"name": ["a"], "embedding": [[1.0, 0, 0]]}, "no column named label; it has: name, embedding"),
    ({"label": ["a", None], "embedding": [[1.0, 0, 0]] * 2}, "empty label in row 1"),
    ({"label": ["a"], "embedding": ["[1, 0, 0]"]}, "list of numbers"),
    ({"label": ["a"], "embedding": [["1", "0", "0"]]}, "list of numbers"),
    ({"label": ["a", "b"], "embedding": [[1.0, 0, 0], None]}, "1 rows have no embedding"),
    ({"label": ["a", "b"], "embedding": [[1.0, 0, 0], [1.0, 0]]}, "same length"),
    ({"label": ["a"], "embedding": [[1.0, None, 0]]}, "missing values"),
    ({"label": ["a"], "embedding": [[1.0, 0]]}, "at least 3 dimensions"),
    ({"label": ["a", "b"], "embedding": [[1.0, 0, 0], [0.0, 0, 0]]}, "row 1 .* all zeros"),
    ({"label": pa.array([], pa.string()), "embedding": pa.array([], pa.list_(pa.float32()))}, "no rows"),
])
def test_load_parquet_rejects_bad_input(tmp_path, columns, message):
    with pytest.raises(ValueError, match=message):
        embed.load_parquet([write_parquet(tmp_path, columns)])


def test_parquet_and_npy_give_the_same_map(tmp_path):
    E = unit_rows(20, 6)
    expected = run_main(tmp_path, 20, "--model", "m")
    path = write_parquet(tmp_path, {"label": [f"item {i}" for i in range(20)], "embedding": E.tolist()})
    out = tmp_path / "parquet.json"
    embed.main(["--embeddings", str(path), "--out", str(out), "--k", "4", "--model", "m"])
    assert json.loads(out.read_text(encoding="utf-8")) == expected


@pytest.mark.parametrize("n, k", [(12, 11), (400, 8)])  # every other point, and a normal case
def test_approximate_neighbors_agrees_with_exact_search(n, k):
    E = unit_rows(n, 8).astype(np.float32)
    idx, sim = embed.approximate_neighbors(E, k)
    assert idx.shape == sim.shape == (n, k)
    assert all(i not in row and len(set(row)) == k for i, row in enumerate(idx.tolist()))
    assert (np.diff(sim, axis=1) <= 0).all()
    assert np.allclose(sim, np.einsum("ij,ikj->ik", E, E[idx]), atol=1e-6)
    assert embed.estimate_recall(E, idx) > 0.95
    assert np.array_equal(embed.approximate_neighbors(E, k)[0], idx)


def test_approximate_neighbors_repairs_rows_the_search_left_short(monkeypatch):
    E = unit_rows(40, 5).astype(np.float32)
    exact, _ = embed.nearest_neighbors(E, 4)

    class Stub:
        def __init__(self, data, **options):
            graph = np.column_stack([np.arange(40), exact])
            graph[3, 2:] = -1  # nothing found beyond the first neighbour
            graph[5] = [exact[5, 0], exact[5, 1], exact[5, 2], exact[5, 3], 5]  # itself, but not first
            self.neighbor_graph = graph, None

    monkeypatch.setattr("pynndescent.NNDescent", Stub)
    assert np.array_equal(embed.approximate_neighbors(E, 4)[0], exact)


def test_estimate_recall_counts_missing_neighbours():
    E = unit_rows(50, 5)
    idx, _ = embed.nearest_neighbors(E, 4)
    assert embed.estimate_recall(E, idx) == 1
    idx[:, 0] = np.arange(50)  # a point is never its own neighbour, so one in four is now wrong
    assert embed.estimate_recall(E, idx) == 0.75


def test_auto_search_is_approximate_only_above_the_limit(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(embed, "EXACT_MAX_POINTS", 20)
    monkeypatch.setattr(embed, "approximate_neighbors", lambda E, k: calls.append(len(E)) or embed.nearest_neighbors(E, k))
    run_main(tmp_path, 20)
    run_main(tmp_path, 21)
    run_main(tmp_path, 22, "--search", "exact")
    run_main(tmp_path, 19, "--search", "approximate")
    assert calls == [21, 19]


def test_find_groups_recovers_clear_clusters_and_names_them_by_shared_words():
    kinds = ["river boat"] * 12 + ["railway station"] * 8 + ["film"] * 4
    labels = [f"The {kind} {i}" for i, kind in enumerate(kinds)]
    near = np.repeat([[0.0, 0, 0], [50, 0, 0], [0, 50, 0]], [12, 8, 4], axis=0) + unit_rows(24, 3)
    group, groups = embed.find_groups(labels, unit_rows(24, 6), near, 3)
    assert group == [0] * 12 + [1] * 8 + [2] * 4  # largest first
    assert [set(g.name.split(", ")) for g in groups] == [{"river", "boat"}, {"railway", "station"}, {"film"}]
    assert not any(g.mixed for g in groups)


def test_find_groups_survives_coinciding_points():
    with pytest.warns(match="distinct clusters"):
        group, groups = embed.find_groups(list("abcdef"), unit_rows(6, 4), np.repeat(np.eye(3)[:2], 3, axis=0), 4)
    assert sorted(set(group)) == [0, 1] and len(groups) == 2


@pytest.mark.parametrize("count", [0, 7])
def test_find_groups_rejects_a_bad_count(count):
    with pytest.raises(ValueError, match="number of groups"):
        embed.find_groups(list("abcdef"), unit_rows(6, 4), unit_rows(6, 3), count)


def test_name_groups_falls_back_to_the_most_typical_item_and_keeps_names_unique():
    E = np.array([[1, 0, 0], [0.9, 0.1, 0], [0.9, -0.1, 0], [0, 1, 0]])
    assert embed.name_groups(["mid", "left", "right", "x" * 60], E, np.array([0, 0, 0, 1])) == ["mid", "x" * 39 + "…"]
    assert embed.name_groups(["same"] * 3, np.eye(3), np.array([0, 1, 2])) == ["same", "same (2)", "same (3)"]
    words = ["atm fees", "atms fees", "atm fees", "atms fees", "pin", "pin"]
    name = embed.name_groups(words, unit_rows(6, 4), np.array([0] * 4 + [1] * 2))[0]
    assert len({"atm", "atms"} & set(name.split(", "))) == 1  # not both forms of one word


def test_groups_are_found_only_when_missing_or_asked_for(tmp_path):
    found = run_main(tmp_path, 60)
    assert found["autoGroups"] and len(found["groups"]) == 5 and not any(found["mixed"])
    assert run_main(tmp_path, 60) == found
    off = run_main(tmp_path, 60, "--groups", "0")
    assert not off["autoGroups"] and off["groups"] == ["Ungrouped"]
    labels = write_csv(tmp_path, "label,group\n" + "".join(f"item {i},{'ab'[i % 2] if i else ''}\n" for i in range(60)))
    args = ["--embeddings", str(write_npy(tmp_path, unit_rows(60, 6))), "--labels", str(labels), "--out", str(tmp_path / "o")]
    embed.main(args)
    assert json.loads((tmp_path / "o").read_text())["groups"] == ["Ungrouped", "b", "a"]
    embed.main([*args, "--groups", "3"])
    assert len(json.loads((tmp_path / "o").read_text())["groups"]) == 3


def write_parts(folder, *parts):
    folder.mkdir()
    for i, columns in enumerate(parts):
        pq.write_table(pa.table(columns), folder / f"part-{i}.parquet")
    return folder


def test_several_parquet_files_give_the_same_map_as_one(tmp_path):
    E, labels, groups = unit_rows(20, 6).tolist(), [f"item {i}" for i in range(20)], ["b", "a", "c", "a"] * 5
    columns = {"label": labels, "group": groups, "embedding": E}
    whole = write_parquet(tmp_path, columns)
    folder = write_parts(tmp_path / "parts", *({k: v[a:b] for k, v in columns.items()} for a, b in [(0, 7), (7, 8), (8, 20)]))
    (folder / "_metadata.parquet").write_text("not data")
    (folder / "notes.txt").write_text("not data")
    maps = []
    for paths in ([whole], [folder], sorted(folder.glob("part-*"))):
        out = tmp_path / "out.json"
        embed.main(["--embeddings", *map(str, paths), "--out", str(out), "--k", "4"])
        maps.append(json.loads(out.read_text(encoding="utf-8")))
    assert [m.pop("model") for m in maps] == ["items", "parts", "part-0"]
    assert maps[0] == maps[1] == maps[2] and maps[0]["groups"] == ["b", "a", "c"]


def test_load_parquet_accepts_empty_parts_and_parts_without_groups(tmp_path):
    empty = {"label": pa.array([], pa.string()), "embedding": pa.array([], pa.list_(pa.float32()))}
    folder = write_parts(tmp_path / "parts", empty, {"label": ["a"], "embedding": [[1.0, 0, 0]]},
                         {"label": ["b"], "group": ["g"], "embedding": [[0, 1.0, 0]]})
    labels, group, groups, E = embed.load_parquet(embed.parquet_files([folder]))
    assert labels == ["a", "b"] and group == [0, 1] and [g.name for g in groups] == ["Ungrouped", "g"]
    assert np.array_equal(E, np.eye(3)[:2])


def test_several_parquet_files_must_fit_together(tmp_path):
    folder = write_parts(tmp_path / "parts", {"label": ["a"], "embedding": [[1.0, 0, 0]]},
                         {"label": ["b"], "embedding": [[1.0, 0, 0, 0]]})
    with pytest.raises(ValueError, match="part-1.parquet: embeddings have 4 dimensions, but earlier files have 3"):
        embed.load_parquet(embed.parquet_files([folder]))
    with pytest.raises(ValueError, match="more than once"):
        embed.parquet_files([folder, folder / "part-0.parquet"])
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no Parquet files"):
        embed.parquet_files([tmp_path / "empty"])


def test_details_from_parquet_parts_follow_the_items(tmp_path):
    E = unit_rows(12, 5).tolist()
    rows = {"label": [f"item {i}" for i in range(12)], "embedding": E,
            "text": [f"text {i}" for i in range(11)] + [None], "score": list(range(12))}
    folder = write_parts(tmp_path / "parts", {k: v[:5] for k, v in rows.items()}, {k: v[5:] for k, v in rows.items()})
    out = tmp_path / "out.json"
    embed.main(["--embeddings", str(folder), "--out", str(out), "--k", "3", "--details", "text", "score"])
    details = json.loads(out.read_text(encoding="utf-8"))["details"]
    assert details["columns"] == ["text", "score"]
    assert details["rows"] == [[f"text {i}" if i < 11 else "", str(i)] for i in range(12)]


def test_details_from_csv(tmp_path):
    labels = write_csv(tmp_path, 'label,url\na,https://x.test\nb,\n"c"," y "\n')
    assert embed.load_details([labels], ["url"]) == {"columns": ["url"], "rows": [["https://x.test"], [""], ["y"]]}


def test_unknown_detail_columns_are_reported(tmp_path):
    with pytest.raises(ValueError, match="no column named nope; it has: label, url"):
        embed.load_details([write_csv(tmp_path, "label,url\na,b\n")], ["url", "nope"])
    with pytest.raises(ValueError, match="no column named nope; it has: label, embedding"):
        embed.load_details([write_parquet(tmp_path, {"label": ["a"], "embedding": [[1.0]]})], ["nope"])


def test_details_need_embeddings_and_are_absent_by_default(tmp_path, capsys):
    with pytest.raises(SystemExit):
        embed.main(["--details", "text"])
    assert "--details needs --embeddings" in capsys.readouterr().err
    assert "details" not in run_main(tmp_path, 12, "--k", "3")


def run_words(tmp_path, monkeypatch, *options):
    E = unit_rows(12, 6)
    monkeypatch.setattr(embed, "embed_words", lambda words, model: E)
    source, out = tmp_path / "words.json", tmp_path / "out.json"
    source.write_text(json.dumps({"a": [f"a{i}" for i in range(6)], "b": [f"b{i}" for i in range(6)]}), encoding="utf-8")
    embed.main(["--words", str(source), "--out", str(out), "--k", "3", *options])
    return json.loads(out.read_text(encoding="utf-8")), E


def test_vectors_are_stored_for_the_model_the_page_can_run(tmp_path, monkeypatch):
    payload, E = run_words(tmp_path, monkeypatch)
    vectors = np.frombuffer(base64.b64decode(payload["vectors"]), dtype=np.int8).reshape(E.shape)
    assert np.abs(vectors / 127 - E).max() <= 0.5 / 127 + 1e-6


def test_vectors_are_left_out_of_every_other_map(tmp_path, monkeypatch):
    assert "vectors" not in run_words(tmp_path, monkeypatch, "--model", "org/other")[0]
    assert "vectors" not in run_main(tmp_path, 12, "--k", "3")


def test_search_by_meaning_stores_the_vectors_of_your_own_embeddings(tmp_path, monkeypatch):
    monkeypatch.setattr(embed, "SEARCH_DIMS", 6)
    payload = run_main(tmp_path, 12, "--search-by-meaning")
    vectors = np.frombuffer(base64.b64decode(payload["vectors"]), dtype=np.int8).reshape(12, 6)
    assert np.abs(vectors / 127 - unit_rows(12, 6)).max() <= 0.5 / 127 + 1e-6


def test_search_by_meaning_refuses_vectors_of_another_model(tmp_path, monkeypatch, capsys):
    with pytest.raises(ValueError, match="6 dimensions.*384"):
        run_main(tmp_path, 12, "--search-by-meaning")
    with pytest.raises(SystemExit):
        run_words(tmp_path, monkeypatch, "--model", "org/other", "--search-by-meaning")
    assert "--search-by-meaning needs" in capsys.readouterr().err
