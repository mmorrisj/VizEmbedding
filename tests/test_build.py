import base64
import json
import re

import pytest

import build
import embed

PAGE = {"title": "T", "item": "word", "items": "words", "example": "", "description": "D.", "links": {}}
TEMPLATE = "<script>const PAGE=/*PAGE*/;</script><script>const EMBEDDING_DATA=/*DATA*/;</script><script type=module>/*APP*/</script>"


def test_render_fills_every_placeholder():
    html = build.render(TEMPLATE, "run();\n", '{"a":1}\n', PAGE)
    assert html == f'<script>const PAGE={json.dumps(PAGE)};</script>' '<script>const EMBEDDING_DATA={"a":1};</script><script type=module>run();</script>'


def test_render_escapes_script_end_tags_in_data():
    data = json.dumps({"words": ["</script><b>", "/*APP*/"]})
    html = build.render(TEMPLATE, "run();", data, PAGE)
    assert html.count("</script>") == 3  # only the template's own
    assert html.count("run();") == 1  # a placeholder-like word in the data is left alone
    inlined = html.split("EMBEDDING_DATA=")[1].split(";</script>")[0]
    assert json.loads(inlined) == json.loads(data)


@pytest.mark.parametrize("template", ["/*APP*/ /*DATA*/", "/*DATA*/ /*PAGE*/", "/*APP*/ /*DATA*/ /*DATA*/ /*PAGE*/"])
def test_render_rejects_templates_without_exactly_one_of_each_placeholder(template):
    with pytest.raises(ValueError):
        build.render(template, "", "{}", PAGE)


def test_render_rejects_app_code_that_would_close_the_script_element():
    with pytest.raises(ValueError):
        build.render(TEMPLATE, 'x = "</script>"', "{}", PAGE)


def test_bundle_inlines_local_modules_and_keeps_package_imports(tmp_path):
    (tmp_path / "app.js").write_text(
        "import * as THREE from 'three';\nimport { A, twice } from './lib.js';\nrun(twice(A));\n", encoding="utf-8")
    (tmp_path / "lib.js").write_text(
        "export const A = 2;\nconst hidden = 1;\nexport function twice(x) {\n  return x * 2;\n}\n", encoding="utf-8")
    bundled = build.bundle(tmp_path / "app.js")
    assert "import * as THREE from 'three';" in bundled
    assert "./lib.js'" not in bundled and "export" not in bundled.replace("exported", "")
    assert "const A = 2;\nconst hidden = 1;\nfunction twice(x) {" in bundled
    assert bundled.index("function twice") < bundled.index("run(twice(A));")


@pytest.mark.parametrize("app, lib", [
    ("import { a } from './lib.js';\n", "import { b } from './other.js';\nexport const a = 1;\n"),  # nested import
    ("import { a } from './lib.js';\n", "export default 1;\n"),  # unsupported export form
    ("import { a } from './lib.js';\n", "const a = 1;\nexport { a };\n"),  # unsupported export form
    ("import lib from './lib.js';\n", "export const a = 1;\n"),  # default import is not inlined
    ("import * as lib from './lib.js';\n", "export const a = 1;\n"),  # namespace import is not inlined
])
def test_bundle_rejects_what_it_cannot_inline(tmp_path, app, lib):
    (tmp_path / "app.js").write_text(app, encoding="utf-8")
    (tmp_path / "lib.js").write_text(lib, encoding="utf-8")
    with pytest.raises(ValueError):
        build.bundle(tmp_path / "app.js")


def test_committed_page_is_up_to_date():
    committed = (build.ROOT / "embedding-map.html").read_text(encoding="utf-8")
    assert committed == build.build(), "embedding-map.html is stale: run `python build.py`"


def test_bundle_accepts_async_function_exports(tmp_path):
    (tmp_path / "app.js").write_text("import { load } from './lib.js';\nawait load();\n", encoding="utf-8")
    (tmp_path / "lib.js").write_text("export async function load() {\n  return 1;\n}\n", encoding="utf-8")
    assert "\nasync function load() {" in build.bundle(tmp_path / "app.js")


SMALL_DATA = {
    "model": "m", "dims": 4, "groups": ["a", "b"], "words": ["x", "é y", "z"], "group": [0, 1, 1],
    "tsne": [[1.5, -2.25, 3.0], [0.1, 0.2, 0.3], [4.0, 5.0, 6.0]],
    "pca": [[9.0, 8.0, 7.0], [6.0, 5.0, 4.0], [3.0, 2.0, 1.0]],
    "kept": {"tsne": 0.6, "pca": 0.3},
    "nn": [[[1, 0.445], [2, -0.1]], [[0, 0.445], [2, 0.3]], [[1, 0.3], [0, -0.1]]],
}


def test_split_data_packs_little_endian_arrays():
    import struct

    manifest, files = build.split_data(SMALL_DATA)
    assert (manifest["version"], manifest["count"], manifest["neighborCount"]) == (1, 3, 2)
    assert manifest["colors"] == [None, None] and manifest["mixed"] == [False, False]
    assert manifest["method"] == "tsne" and manifest["autoGroups"] is False
    assert build.split_data({**SMALL_DATA, "autoGroups": True})[0]["autoGroups"] is True
    assert build.split_data({**SMALL_DATA, "method": "umap"})[0]["method"] == "umap"
    assert json.loads(files["manifest.json"]) == manifest
    assert set(files) == {"manifest.json", *manifest["files"].values()}
    names = manifest["files"]
    assert json.loads(files[names["words"]]) == SMALL_DATA["words"]
    assert struct.unpack("<3H", files[names["group"]]) == (0, 1, 1)
    assert struct.unpack("<9f", files[names["tsne"]])[:3] == (1.5, -2.25, 3.0)
    assert struct.unpack("<9f", files[names["pca"]])[-3:] == (3.0, 2.0, 1.0)
    assert struct.unpack("<6I", files[names["neighborIndex"]]) == (1, 2, 0, 2, 1, 0)
    assert struct.unpack("<6h", files[names["neighborSimilarity"]]) == (445, -100, 445, 300, 300, -100)


@pytest.mark.parametrize("change", [
    {"group": [0, 1]},  # wrong length
    {"tsne": SMALL_DATA["tsne"][:2]},  # wrong length
    {"nn": [[[1, 0.4], [2, 0.1]], [[0, 0.4]], [[1, 0.3], [0, 0.1]]]},  # ragged neighbours
])
def test_split_data_rejects_inconsistent_data(change):
    with pytest.raises(ValueError):
        build.split_data({**SMALL_DATA, **change})


def test_split_build_writes_a_page_that_points_at_its_data(tmp_path):
    build.main(["--split", "--out", str(tmp_path)])
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'const EMBEDDING_DATA={"manifest": "data/manifest.json"};' in html
    assert '"words":' not in html  # the data itself is not inlined
    manifest = json.loads((tmp_path / "data" / "manifest.json").read_text(encoding="utf-8"))
    count, k = manifest["count"], manifest["neighborCount"]
    sizes = {"group": 2 * count, "tsne": 12 * count, "pca": 12 * count,
             "neighborIndex": 4 * count * k, "neighborSimilarity": 2 * count * k}
    for key, size in sizes.items():
        assert (tmp_path / "data" / manifest["files"][key]).stat().st_size == size, key


def test_out_sets_the_single_file_destination(tmp_path):
    build.main(["--out", str(tmp_path / "page.html")])
    assert (tmp_path / "page.html").read_text(encoding="utf-8") == build.build()


def test_render_escapes_wording_in_html_and_script():
    page = {**PAGE, "title": '</script><b a="1">&', "example": "x"}
    html = build.render("<h1>{{title}}</h1><i>{{search}}</i>" + TEMPLATE, "run();", '{"w":"{{title}}"}', page)
    assert html.startswith("<h1>&lt;/script&gt;&lt;b a=&quot;1&quot;&gt;&amp;</h1><i>Search words, e.g. x</i>")
    assert html.count("</script>") == 3  # only the template's own
    assert '{"w":"{{title}}"}' in html  # a placeholder-like word in the data is left alone


def test_load_page_fills_defaults(tmp_path):
    path = tmp_path / "page.json"
    assert build.load_page(path) == {**build.PAGE_DEFAULTS, "items": "items"}
    path.write_text('{"title": "Tickets", "item": "ticket"}', encoding="utf-8")
    page = build.load_page(path)
    assert (page["title"], page["item"], page["items"], page["example"]) == ("Tickets", "ticket", "tickets", "")


@pytest.mark.parametrize("text", ["[]", '{"titel": "x"}', '{"title": ""}', '{"item": 3}', '{"items": null}'])
def test_load_page_rejects_bad_settings(tmp_path, text):
    path = tmp_path / "page.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        build.load_page(path)


@pytest.fixture
def own_map(tmp_path):
    (tmp_path / "mine.json").write_text(json.dumps({**SMALL_DATA, "model": "my-model"}), encoding="utf-8")
    (tmp_path / "wording.json").write_text('{"title": "My tickets", "item": "ticket"}', encoding="utf-8")
    return tmp_path


def committed_files():
    return {name: (build.ROOT / name).read_bytes() for name in ("data.json", "page.json", "embedding-map.html")}


def test_data_and_page_options_build_another_map_without_touching_the_repo(own_map):
    before = committed_files()
    options = ["--data", str(own_map / "mine.json"), "--page", str(own_map / "wording.json")]
    build.main([*options, "--out", str(own_map / "page.html")])
    build.main([*options, "--split", "--out", str(own_map / "site")])
    single = (own_map / "page.html").read_text(encoding="utf-8")
    assert "<title>My tickets</title>" in single and '"model": "my-model"' in single
    assert "<title>My tickets</title>" in (own_map / "site" / "index.html").read_text(encoding="utf-8")
    manifest = json.loads((own_map / "site" / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"] == "my-model"
    assert committed_files() == before


@pytest.mark.parametrize("option, name", [("--data", "mine.json"), ("--page", "wording.json")])
def test_another_map_never_overwrites_the_committed_page_by_default(own_map, capsys, option, name):
    before = committed_files()
    with pytest.raises(SystemExit):
        build.main([option, str(own_map / name)])
    assert "need --out" in capsys.readouterr().err
    assert committed_files() == before


@pytest.mark.parametrize("split", [[], ["--split"]])
@pytest.mark.parametrize("option, name, problem", [
    ("--data", "missing.json", "no such file"),
    ("--page", "missing.json", "no such file"),
    ("--data", "wording.json", "wording.json: not map data"),
])
def test_wrong_files_are_rejected_before_anything_is_written(own_map, capsys, split, option, name, problem):
    with pytest.raises((SystemExit, ValueError)) as error:
        build.main([option, str(own_map / name), *split, "--out", str(own_map / "out")])
    assert problem in capsys.readouterr().err + str(error.value)
    assert not (own_map / "out").exists()


DETAILS = {"columns": ["text"], "rows": [["one"], ["é"], [""]]}


def test_split_build_keeps_details_in_their_own_file():
    manifest, files = build.split_data({**SMALL_DATA, "details": DETAILS})
    assert json.loads(files[manifest["files"]["details"]]) == DETAILS
    assert "details" not in build.split_data(SMALL_DATA)[0]["files"]
    with pytest.raises(ValueError, match="details"):
        build.split_data({**SMALL_DATA, "details": {"columns": ["text"], "rows": [["one"]]}})


def test_rebuilding_without_details_removes_the_old_ones(own_map):
    data, site = own_map / "mine.json", own_map / "site"
    for details, expected in [({"details": DETAILS}, True), ({}, False)]:
        data.write_text(json.dumps({**SMALL_DATA, **details}), encoding="utf-8")
        build.main(["--data", str(data), "--split", "--out", str(site)])
        assert (site / "data" / "details.json").exists() == expected


def test_split_build_keeps_vectors_in_their_own_file(own_map):
    vectors = bytes(range(12))  # 3 items x 4 dimensions
    data, site = own_map / "mine.json", own_map / "site"
    stored = site / "data" / "vectors.i8.bin"
    for extra, exists in [({"vectors": base64.b64encode(vectors).decode()}, True), ({}, False)]:
        data.write_text(json.dumps({**SMALL_DATA, **extra}), encoding="utf-8")
        build.main(["--data", str(data), "--split", "--out", str(site)])
        manifest = json.loads((site / "data" / "manifest.json").read_text(encoding="utf-8"))
        assert ("vectors" in manifest["files"]) == stored.exists() == exists
        assert not exists or stored.read_bytes() == vectors
    with pytest.raises(ValueError, match="vectors"):
        build.split_data({**SMALL_DATA, "vectors": base64.b64encode(vectors[:-1]).decode()})


def test_page_and_scripts_agree_on_the_map_and_panel_sizes():
    app = (build.ROOT / "app.js").read_text(encoding="utf-8")
    template = (build.ROOT / "template.html").read_text(encoding="utf-8")
    assert f"MAP_RADIUS = {embed.LAYOUT_RADIUS};" in app
    share = float(re.search(r"PANEL_SHARE = ([\d.]+);", app)[1])
    assert f"max-height:{share:.0%}" in template


def test_page_links_are_shown_escaped():
    page = {**build.PAGE_DEFAULTS, "items": "items", "links": {"News & <more>": "https://example.org/?a=1&b=2"}}
    out = build.render("{{links}}" + TEMPLATE, "run();", "{}", page)
    assert '<a href="https://example.org/?a=1&amp;b=2">News &amp; &lt;more&gt;</a>' in out


def test_a_page_without_links_has_no_link_list():
    assert "<nav" not in build.render("{{links}}" + TEMPLATE, "run();", "{}", {**build.PAGE_DEFAULTS, "items": "items"})


@pytest.mark.parametrize("links", [
    ["https://example.org"], {"Bad": "javascript:alert(1)"}, {"Bad": "news/"}, {"Bad": 1}, {" ": "https://example.org"},
])
def test_load_page_rejects_bad_links(tmp_path, links):
    path = tmp_path / "page.json"
    path.write_text(json.dumps({"links": links}), encoding="utf-8")
    with pytest.raises(ValueError, match="links"):
        build.load_page(path)


@pytest.mark.parametrize("name, others", [
    ("page.json", ("news/", "lessons/")), ("training/news_page.json", ("", "lessons/")),
])
def test_site_maps_link_to_the_other_pages(name, others):
    links = build.load_page(build.ROOT / name)["links"]
    assert sorted(links.values()) == sorted(f"https://mmorrisj.github.io/VizEmbedding/{other}" for other in others)
