"""Make the explorable map of all the headlines -> training/data/news_map.json, with the root embed.py."""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

import embed


def main():
    import pandas as pd
    df = pd.read_csv(HERE / "data" / "headlines.csv", dtype=str)
    df["embedding"] = list(embed.embed_words(df.title.tolist()))
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "headlines.parquet"
        df.to_parquet(source)
        embed.main(["--embeddings", str(source), "--label-column", "title", "--group-column", "section",
                    "--details", "date", "url", "license", "--search-by-meaning",
                    "--model", embed.DEFAULT_MODEL, "--out", str(HERE / "data" / "news_map.json")])


if __name__ == "__main__":
    main()
