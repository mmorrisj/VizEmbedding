"""Inline app.js (with its local modules) and data.json into template.html -> embedding-map.html"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parent
# A whole-line named import of a sibling file, e.g.  import { a, b } from './picking.js';
LOCAL_IMPORT = re.compile(r"^import \{[^}]*\} from '\./([\w.-]+\.js)';[ \t]*\n", re.M)


def bundle(entry: Path) -> str:
    """Return the entry script with each local named import replaced by that module's source.

    The built page is one file that opens straight from disk, where a browser will not load
    sibling modules, so local modules are pasted in with their `export` keywords removed.
    This is deliberately minimal: a local module may only use `export const|function|class`
    and may not import anything itself. Imports of packages (three.js) are left alone.
    """

    def inline(match: re.Match) -> str:
        name = match.group(1)
        source = (entry.parent / name).read_text(encoding="utf-8")
        if re.search(r"^import\b", source, re.M):
            raise ValueError(f"{name}: local modules may not import other modules")
        if re.search(r"^export\s+(?!(const|function|class)\b)", source, re.M):
            raise ValueError(f"{name}: only `export const`, `export function` and `export class` are supported")
        body = re.sub(r"^export\s+", "", source, flags=re.M).strip()
        return f"// ---- inlined from {name}\n{body}\n// ---- end of {name}\n"

    bundled = LOCAL_IMPORT.sub(inline, entry.read_text(encoding="utf-8"))
    leftover = re.search(r"^import\b[^\n]*from\s*['\"]\.{1,2}/[^\n]*", bundled, re.M)
    if leftover:
        raise ValueError(f"{entry.name}: unsupported local import: {leftover.group(0)}")
    return bundled


def render(template: str, app: str, data: str) -> str:
    """Fill the /*APP*/ and /*DATA*/ placeholders in the template."""
    for name in ("APP", "DATA"):
        if template.count(f"/*{name}*/") != 1:
            raise ValueError(f"template must contain /*{name}*/ exactly once")
    if "</script" in app.lower():
        raise ValueError("the page script must not contain '</script'")
    # "</" inside the JSON would end the script element early; "<\/" means the same in JSON and JS.
    parts = {"APP": app.strip(), "DATA": data.strip().replace("</", "<\\/")}
    return re.sub(r"/\*(APP|DATA)\*/", lambda m: parts[m.group(1)], template)


def build(root: Path = ROOT) -> str:
    """Return the full page for the sources in `root`."""
    read = lambda name: (root / name).read_text(encoding="utf-8")
    return render(read("template.html"), bundle(root / "app.js"), read("data.json"))


def main() -> None:
    (ROOT / "embedding-map.html").write_text(build(), encoding="utf-8")


if __name__ == "__main__":
    main()
