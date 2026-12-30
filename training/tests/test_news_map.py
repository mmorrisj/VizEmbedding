import csv
import json
from pathlib import Path

import build

HERE = Path(__file__).parent.parent
MAP = HERE / "data" / "news_map.json"


def test_map_matches_the_headlines():
    # Also keeps headlines that were filtered out of the lessons off the map.
    data = json.loads(MAP.read_text(encoding="utf-8"))
    with open(HERE / "data" / "headlines.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert data["words"] == [row["title"] for row in rows], "run training/news_map.py"
    assert [data["groups"][g] for g in data["group"]] == [row["section"] for row in rows]
    assert data["details"] == {"columns": ["date", "url", "license"],
                               "rows": [[row["date"], row["url"], row["license"]] for row in rows]}


def test_map_builds_with_search_by_meaning_and_credit(tmp_path):
    page = HERE / "news_page.json"
    build.main(["--split", "--data", str(MAP), "--page", str(page), "--out", str(tmp_path)])
    assert (tmp_path / "data" / "vectors.i8.bin").stat().st_size == 2000 * 384
    assert "Wikinews contributors" in (tmp_path / "index.html").read_text(encoding="utf-8")
