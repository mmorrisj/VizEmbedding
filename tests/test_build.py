import json

import pytest

import build

TEMPLATE = "<script>const EMBEDDING_DATA=/*DATA*/;</script><script type=module>/*APP*/</script>"


def test_render_fills_both_placeholders():
    html = build.render(TEMPLATE, "run();\n", '{"a":1}\n')
    assert html == '<script>const EMBEDDING_DATA={"a":1};</script><script type=module>run();</script>'


def test_render_escapes_script_end_tags_in_data():
    data = json.dumps({"words": ["</script><b>", "/*APP*/"]})
    html = build.render(TEMPLATE, "run();", data)
    assert html.count("</script>") == 2  # only the template's own
    assert html.count("run();") == 1  # a placeholder-like word in the data is left alone
    inlined = html.split("EMBEDDING_DATA=")[1].split(";</script>")[0]
    assert json.loads(inlined) == json.loads(data)


@pytest.mark.parametrize("template", ["/*APP*/", "/*DATA*/", "/*APP*/ /*DATA*/ /*DATA*/"])
def test_render_rejects_templates_without_exactly_one_of_each_placeholder(template):
    with pytest.raises(ValueError):
        build.render(template, "", "{}")


def test_render_rejects_app_code_that_would_close_the_script_element():
    with pytest.raises(ValueError):
        build.render(TEMPLATE, 'x = "</script>"', "{}")
