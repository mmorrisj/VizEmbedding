"""Inline the lesson data into lessons_template.html -> training/lessons.html"""
from pathlib import Path

HERE = Path(__file__).parent


def fill(template, **data):
    """Replace each /*NAME*/ marker with JSON that is safe inside a <script> tag."""
    for name, text in data.items():
        marker = f"/*{name}*/"
        if template.count(marker) != 1:
            raise ValueError(f"template must contain {marker} exactly once")
        template = template.replace(marker, text.replace("</", "<\\/"))
    return template


def main():
    read = lambda name: (HERE / name).read_text(encoding="utf-8")
    page = fill(read("lessons_template.html"), WORDS=read("data/words.json"), NEWS=read("data/news.json"))
    (HERE / "lessons.html").write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
