"""Inline the lesson data into lessons_template.html -> training/lessons.html (or --out)."""
import argparse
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the lesson page.")
    parser.add_argument("--out", type=Path, default=HERE / "lessons.html")
    out = parser.parse_args(argv).out
    read = lambda name: (HERE / name).read_text(encoding="utf-8")
    page = fill(read("lessons_template.html"), WORDS=read("data/words.json"), NEWS=read("data/news.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
