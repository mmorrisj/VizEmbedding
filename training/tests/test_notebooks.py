"""Run every notebook top to bottom, including the hidden solutions."""
import json
import re
from pathlib import Path
import pytest

FOLDER = Path(__file__).parent.parent / "notebooks"
HEADLINES = FOLDER.parent / "data/headlines.csv"


@pytest.mark.parametrize("path", sorted(FOLDER.glob("*.ipynb")), ids=lambda p: p.stem)
@pytest.mark.filterwarnings("ignore")
def test_notebook_runs(path, monkeypatch):
    pytest.importorskip("sentence_transformers")
    matplotlib = pytest.importorskip("matplotlib")
    if not HEADLINES.exists():
        pytest.skip("run training/prepare_data.py first")
    matplotlib.use("Agg")
    # Each way of starting Python must find the data.
    monkeypatch.chdir([FOLDER, FOLDER.parent, FOLDER.parent.parent][int(path.stem[1]) % 3])
    scope = {}
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        src = "".join(cell["source"])
        for code in [src] if cell["cell_type"] == "code" else re.findall(r"```python\n(.*?)```", src, re.S):
            exec(compile(code, f"{path.stem}:{cell['id']}", "exec"), scope)
