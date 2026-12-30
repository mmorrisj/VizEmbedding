"""Sample clean headlines from the Guardian dataset into training/data/headlines.csv.

Uses the Hugging Face dataset Stefan171/TheGuardian-Articles (about 550 MB, downloaded
on first use). Only the headline, section, date and link are kept, never article text.
The output is ignored by Git: the rights to republish the headlines have not been checked.
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"

SECTIONS = ["Football", "Business", "Film", "Music", "Books", "Politics", "Science", "Opinion"]
PER_SECTION = 250
COLUMNS = {"Article Title": "title", "Article Category": "section",
           "Publication Date": "date", "URL": "url"}


def clean(df):
    """Drop unusable rows and strip bylines such as '... | Jane Doe'."""
    df = df.rename(columns=COLUMNS)[list(COLUMNS.values())].dropna()
    df = df[df.section.isin(SECTIONS) & df.url.str.startswith("https://www.theguardian.com/")]
    title = (df.title.str.replace(r"\s+\|\s+[^|]*$", "", regex=True)
             .str.replace(r"\s+", " ", regex=True).str.strip())
    df = df.assign(title=title, date=df.date.str[:10])
    df = df[df.title.str.split().str.len() >= 4]
    return df[~df.title.str.lower().duplicated()].reset_index(drop=True)


def sample(df, per_section=PER_SECTION):
    return (df.groupby("section", group_keys=False)
            .sample(per_section, random_state=0).reset_index(drop=True))


def main():
    from huggingface_hub import snapshot_download
    folder = Path(snapshot_download("Stefan171/TheGuardian-Articles", repo_type="dataset"))
    raw = pd.concat([pd.read_csv(f, usecols=list(COLUMNS), low_memory=False)
                     for f in sorted(folder.glob("*.csv"))])
    out = sample(clean(raw))
    DATA.mkdir(exist_ok=True)
    out.to_csv(DATA / "headlines.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(len(raw), "rows ->", len(out), "headlines", out.date.min(), "to", out.date.max())


if __name__ == "__main__":
    main()
