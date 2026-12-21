"""Inline app.js and data.json into template.html -> embedding-map.html"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parent


def render(template: str, app: str, data: str) -> str:
    """Fill the /*APP*/ and /*DATA*/ placeholders in the template."""
    for name in ("APP", "DATA"):
        if template.count(f"/*{name}*/") != 1:
            raise ValueError(f"template must contain /*{name}*/ exactly once")
    if "</script" in app.lower():
        raise ValueError("app.js must not contain '</script'")
    # "</" inside the JSON would end the script element early; "<\/" means the same in JSON and JS.
    parts = {"APP": app.strip(), "DATA": data.strip().replace("</", "<\\/")}
    return re.sub(r"/\*(APP|DATA)\*/", lambda m: parts[m.group(1)], template)


def main() -> None:
    read = lambda name: (ROOT / name).read_text(encoding="utf-8")
    html = render(read("template.html"), read("app.js"), read("data.json"))
    (ROOT / "embedding-map.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
