from pathlib import Path
import pytest

pd = pytest.importorskip("pandas")
from prepare_data import SECTIONS, clean

U = "https://www.theguardian.com/x"


def rows(*titles, section="Opinion", url=U):
    return pd.DataFrame({"Article Title": titles, "Article Category": section,
                         "Publication Date": "2020-01-02T03:04:05.000Z", "URL": url})


def test_strips_byline_and_whitespace():
    out = clean(rows("We  should all eat more soup | Jane Doe"))
    assert out.title.tolist() == ["We should all eat more soup"]
    assert out.date.tolist() == ["2020-01-02"]


def test_drops_short_duplicate_missing_and_foreign_rows():
    assert len(clean(rows("Too short", "One two three four", "one two THREE four", None))) == 1
    assert len(clean(rows("One two three four", url="https://example.com/a"))) == 0
    assert len(clean(rows("One two three four", section="Crosswords"))) == 0


SAVED = Path(__file__).parent.parent / "data/headlines.csv"


@pytest.mark.skipif(not SAVED.exists(), reason="run training/prepare_data.py first")
def test_saved_headlines():
    df = pd.read_csv(SAVED)
    assert list(df.columns) == ["title", "section", "date", "url"]   # no article text
    assert df.section.value_counts().to_dict() == {s: 250 for s in SECTIONS}
    assert not df.title.str.lower().duplicated().any() and not df.isna().any().any()
