import json
from build_lessons import HERE, fill, main


def test_data_cannot_close_the_script_tag():
    out = fill("<script>x=/*DATA*/</script>", DATA=json.dumps("</script><b>"))
    assert out.count("</script>") == 1


def test_template_has_both_markers():
    out = fill((HERE / "lessons_template.html").read_text(encoding="utf-8"), WORDS="{}", NEWS="{}")
    assert "const WORDS={},NEWS={};" in out


def test_page_credits_wikinews(tmp_path):
    main(["--out", str(tmp_path / "lessons/index.html")])
    page = (tmp_path / "lessons/index.html").read_text(encoding="utf-8")
    for text in ("https://en.wikinews.org/", "licenses/by/2.5/", "licenses/by/4.0/"):
        assert text in page
    assert "Guardian" not in page.split("<script>const WORDS=")[0] + page.split('<script type="module">')[1]
