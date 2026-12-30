import json
from build_lessons import HERE, fill


def test_data_cannot_close_the_script_tag():
    out = fill("<script>x=/*DATA*/</script>", DATA=json.dumps("</script><b>"))
    assert out.count("</script>") == 1


def test_template_has_both_markers():
    out = fill((HERE / "lessons_template.html").read_text(encoding="utf-8"), WORDS="{}", NEWS="{}")
    assert "const WORDS={},NEWS={};" in out
