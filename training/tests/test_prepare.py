from pathlib import Path
import pytest

pd = pytest.importorskip("pandas")
from prepare_data import SECTIONS, candidates, is_harsh, license_on, published_on


def members(**by_section):
    names = {short.split()[0]: category for category, short in SECTIONS.items()}
    return {c: [] for c in SECTIONS} | {names[s]: rows for s, rows in by_section.items()}


def test_candidates_are_in_exactly_one_section():
    out = candidates(members(Crime=[[1, "Bank robbed in small town"], [2, "Team banned after match fixing"]],
                             Sports=[[2, "Team banned after match fixing"], [3, "Home side  wins the cup"]]))
    assert out.values.tolist() == [[1, "Bank robbed in small town", "Crime"], [3, "Home side wins the cup", "Sports"]]


def test_candidates_drop_short_and_repeated_headlines():
    out = candidates(members(Health=[[1, "Too short"], [2, "One two three four"], [3, "one two THREE four"]]))
    assert out.id.tolist() == [2]


@pytest.mark.parametrize("title", [
    "Man jailed for raping tourist", "Coach accused of sexual abuse", "Two children killed in house fire",
    "Fire at orphanage leaves 12-year-old dead", "Suicide bomber attacks checkpoint", "Former minister found hanged",
    "Police find body in river", "Gunman kills three at shopping centre", "Teacher charged with murder"])
def test_harsh_headlines_are_left_out(title):
    assert is_harsh(title)


@pytest.mark.parametrize("title", [
    "Parliament legalises same-sex marriage", "Canadian sextuplets go home", "Nuclear program is unchanged",
    "Chief executive resigns after merger", "Novelist dies aged 91", "Earthquake kills dozens in Iran",
    "Study compares sex education programs", "Children return to school after strike", "Therapist wins national award"])
def test_ordinary_news_stays_in(title):
    assert not is_harsh(title)


def test_published_on_needs_a_date_and_the_published_marker():
    assert published_on(["Archived", "June 5, 2008", "Published"]) == "2008-06-05"
    assert published_on(["June 5, 2008"]) is None
    assert published_on(["Published", "Health"]) is None


@pytest.mark.parametrize("date, license", [
    ("2005-09-24", "Public domain"), ("2005-09-25", "CC BY 2.5"),
    ("2024-12-16", "CC BY 2.5"), ("2024-12-17", "CC BY 4.0")])
def test_license_follows_the_publication_date(date, license):
    assert license_on(date) == license


def test_saved_headlines():
    df = pd.read_csv(Path(__file__).parent.parent / "data/headlines.csv")
    assert list(df.columns) == ["title", "section", "date", "url", "license"]   # no article text
    assert df.section.value_counts().to_dict() == {s: 250 for s in SECTIONS.values()}
    assert not df.title.str.lower().duplicated().any() and not df.isna().any().any()
    assert df.url.str.startswith("https://en.wikinews.org/wiki/").all()
    assert (df.license == df.date.map(license_on)).all()
    assert not df.title.map(is_harsh).any()
