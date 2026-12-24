"""Build the page from template.html, app.js (with its local modules), data.json and page.json.

python build.py           one self-contained file, embedding-map.html, with the data inlined;
                          opens straight from disk
python build.py --split   a folder (dist/ by default) holding index.html plus the data as binary
                          files; much smaller and faster for large maps, but must be served over HTTP
"""
from __future__ import annotations

import argparse
import html
import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).parent
# A whole-line named import of a sibling file, e.g.  import { a, b } from './picking.js';
# Keep in step with dataset.js, which reads these files.
MANIFEST_VERSION = 1
SIMILARITY_SCALE = 1000  # similarities are stored as 16-bit integers, in thousandths
DATA_DIR = "data"
# The page's wording when page.json is missing or leaves a setting out.
PAGE_DEFAULTS = {
    "title": "Embedding map",
    "item": "item",
    "items": None,  # plural; defaults to item + "s"
    "example": "",  # shown as a hint in the search box
    "description": "",  # empty: the page says where position and color come from
}
DATA_FILES = {
    "words": "words.json",
    "group": "group.u16.bin",
    "tsne": "tsne.f32.bin",
    "pca": "pca.f32.bin",
    "neighborIndex": "nn_index.u32.bin",
    "neighborSimilarity": "nn_sim.i16.bin",
}
LOCAL_IMPORT = re.compile(r"^import \{[^}]*\} from '\./([\w.-]+\.js)';[ \t]*\n", re.M)


def bundle(entry: Path) -> str:
    """Return the entry script with each local named import replaced by that module's source.

    The built page is one file that opens straight from disk, where a browser will not load
    sibling modules, so local modules are pasted in with their `export` keywords removed.
    This is deliberately minimal: a local module may only use `export const|function|class`
    (or `export async function`)
    and may not import anything itself. Imports of packages (three.js) are left alone.
    """

    def inline(match: re.Match) -> str:
        name = match.group(1)
        source = (entry.parent / name).read_text(encoding="utf-8")
        if re.search(r"^import\b", source, re.M):
            raise ValueError(f"{name}: local modules may not import other modules")
        if re.search(r"^export\s+(?!(const|function|class|async\s+function)\b)", source, re.M):
            raise ValueError(f"{name}: only `export const`, `export function` and `export class` are supported")
        body = re.sub(r"^export\s+", "", source, flags=re.M).strip()
        return f"// ---- inlined from {name}\n{body}\n// ---- end of {name}\n"

    bundled = LOCAL_IMPORT.sub(inline, entry.read_text(encoding="utf-8"))
    leftover = re.search(r"^import\b[^\n]*from\s*['\"]\.{1,2}/[^\n]*", bundled, re.M)
    if leftover:
        raise ValueError(f"{entry.name}: unsupported local import: {leftover.group(0)}")
    return bundled


def load_page(path: Path) -> dict[str, str]:
    """Read the page's wording, filling in defaults. A missing file means all defaults."""
    settings = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(settings, dict) or set(settings) - set(PAGE_DEFAULTS):
        raise ValueError(f"{path}: expected an object with only these keys: {', '.join(PAGE_DEFAULTS)}")
    for key, value in settings.items():
        if not isinstance(value, str) or (key in ("title", "item", "items") and not value.strip()):
            raise ValueError(f"{path}: {key} must be a string, and title, item and items cannot be empty")
    page = {**PAGE_DEFAULTS, **settings}
    page["items"] = page["items"] or page["item"] + "s"
    return page


def render(template: str, app: str, data: str, page: dict[str, str]) -> str:
    """Fill the template: /*APP*/, /*DATA*/ and /*PAGE*/ in scripts, {{name}} wording in the HTML."""
    for name in ("APP", "DATA", "PAGE"):
        if template.count(f"/*{name}*/") != 1:
            raise ValueError(f"template must contain /*{name}*/ exactly once")
    if "</script" in app.lower():
        raise ValueError("the page script must not contain '</script'")
    # "</" inside the JSON would end the script element early; "<\/" means the same in JSON and JS.
    script_json = lambda text: text.strip().replace("</", "<\\/")
    parts = {"APP": app.strip(), "DATA": script_json(data), "PAGE": script_json(json.dumps(page, ensure_ascii=False))}
    search = f"Search {page['items']}" + (f", e.g. {page['example']}" if page["example"] else "")
    wording = {name: html.escape(text) for name, text in {**page, "search": search}.items()}
    return re.sub(r"/\*(APP|DATA|PAGE)\*/|\{\{(\w+)\}\}",
                  lambda m: parts[m.group(1)] if m.group(1) else wording[m.group(2)], template)


def _pack(code: str, values: list) -> bytes:
    """Pack numbers as little-endian binary; code is a struct format character."""
    return struct.pack(f"<{len(values)}{code}", *values)


def split_data(data: dict) -> tuple[dict, dict[str, bytes]]:
    """Turn the contents of data.json into (manifest, {file name: bytes}) for the split build."""
    count = len(data["words"])
    neighbor_count = len(data["nn"][0]) if count else 0
    for key in ("group", "tsne", "pca", "nn"):
        if len(data[key]) != count:
            raise ValueError(f"data.json: {key} has {len(data[key])} entries, expected {count}")
    if any(len(row) != neighbor_count for row in data["nn"]):
        raise ValueError("data.json: every word must have the same number of neighbours")
    groups = data["groups"]
    manifest = {
        "version": MANIFEST_VERSION,
        "byteOrder": "little-endian",
        "count": count,
        "neighborCount": neighbor_count,
        "model": data["model"],
        "dims": data["dims"],
        "groups": groups,
        "colors": data.get("colors") or [None] * len(groups),
        "mixed": data.get("mixed") or [False] * len(groups),
        "kept": data["kept"],
        "method": data.get("method", "tsne"),
        "autoGroups": data.get("autoGroups", False),
        "files": DATA_FILES,
    }
    flat = lambda rows: [value for row in rows for value in row]
    files = {
        "manifest.json": json.dumps(manifest, separators=(",", ":")).encode("utf-8"),
        DATA_FILES["words"]: json.dumps(data["words"], ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        DATA_FILES["group"]: _pack("H", data["group"]),
        DATA_FILES["tsne"]: _pack("f", flat(data["tsne"])),
        DATA_FILES["pca"]: _pack("f", flat(data["pca"])),
        DATA_FILES["neighborIndex"]: _pack("I", [j for row in data["nn"] for j, _ in row]),
        DATA_FILES["neighborSimilarity"]: _pack("h", [round(s * SIMILARITY_SCALE) for row in data["nn"] for _, s in row]),
    }
    return manifest, files


def build(root: Path = ROOT) -> str:
    """Return the self-contained page for the sources in `root`."""
    read = lambda name: (root / name).read_text(encoding="utf-8")
    return render(read("template.html"), bundle(root / "app.js"), read("data.json"), load_page(root / "page.json"))


def build_split(out: Path, root: Path = ROOT) -> None:
    """Write index.html and a data/ folder of binary files into `out`."""
    read = lambda name: (root / name).read_text(encoding="utf-8")
    _, files = split_data(json.loads(read("data.json")))
    pointer = json.dumps({"manifest": f"{DATA_DIR}/manifest.json"})
    (out / DATA_DIR).mkdir(parents=True, exist_ok=True)
    page = render(read("template.html"), bundle(root / "app.js"), pointer, load_page(root / "page.json"))
    (out / "index.html").write_text(page, encoding="utf-8")
    for name, content in files.items():
        (out / DATA_DIR / name).write_bytes(content)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the embedding map page.")
    parser.add_argument("--split", action="store_true",
                        help="write index.html plus binary data files instead of one self-contained file")
    parser.add_argument("--out", type=Path, default=None,
                        help="output folder for --split (default: dist), or output file otherwise "
                             "(default: embedding-map.html)")
    args = parser.parse_args(argv)
    if args.split:
        build_split(args.out or ROOT / "dist")
    else:
        (args.out or ROOT / "embedding-map.html").write_text(build(), encoding="utf-8")


if __name__ == "__main__":
    main()
