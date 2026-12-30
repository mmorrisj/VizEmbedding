"""Collect Wikinews headlines -> training/data/headlines.csv.

The result is committed, so you only need this to collect a new sample. It uses Wikinews's
public API and waits whenever the site asks, so it takes several minutes. Progress is kept in
training/.cache/; delete that folder to start from scratch.
"""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
CACHE = HERE / ".cache"
API = "https://en.wikinews.org/w/api.php?"
USER_AGENT = "news-embedding-lessons/1.0"
SECTIONS = {  # Wikinews category: the shorter name used in the lessons
    "Politics and conflicts": "Politics",
    "Crime and law": "Crime",
    "Disasters and accidents": "Disasters",
    "Sports": "Sports",
    "Economy and business": "Business",
    "Science and technology": "Science & tech",
    "Culture and entertainment": "Culture",
    "Health": "Health",
}
PER_SECTION = 250
SPARE = 40  # extra candidates per section, for articles that turn out to be unusable
BATCH = 50  # articles per request, the API's limit

# Headlines left out because learners may find them distressing. Everyday reports of war, disasters
# and deaths stay in. This is a word list, so it can miss some headlines and catch harmless ones.
_CHILD = r"\b(?:child|children|kids?|bab(?:y|ies)|infants?|toddlers?|teen(?:s|ager|agers|age)?|boys?|girls?|school\w*|students?|pupils?|daughters?|sons?|(?:\d|1[0-7])[- ]year[- ]old)\b"
_HARM = r"\b(?:kill(?:s|ed|er|ing)?|dead|deadly|dies?|died|deaths?|shot|shootings?|abus\w+|abduct\w*|kidnap\w*|beaten|poison\w*|drown\w*|captivity|drugged)\b"
HARSH = re.compile("|".join([
    # sexual violence
    r"\brap(?:e|es|ed|ists?|ing)\b", r"\bsex(?:ual|ually)?[- ](?:abus|assault|attack|offen|traffick|exploit|predator|crime|slave|misconduct|harass)",
    r"child (?:sex|brides?)", r"\bsex tour", r"molest", r"pa?edophil", r"prostitut", r"child porn", r"impregnat",
    # children harmed
    f"{_CHILD}.*{_HARM}", f"{_HARM}.*{_CHILD}",
    # suicide
    r"suicid", r"\bhang(?:s|ed)? (?:him|her|them)sel", r"\bhanged\b",
    # murder and graphic violence
    r"murder", r"\bslay(?:s|ing|ings)?\b", r"manslaughter", r"serial kill", r"\bstab(?:s|bed|bing|bings)?\b", r"behead", r"decapitat",
    r"dismember", r"mutilat", r"tortur", r"cannibal", r"massacre", r"genocid", r"lynch", r"strangl",
    r"\bexecut(?:ed|es|ions?)\b", r"lethal injection", r"mass graves?", r"\bsevered\b", r"burn(?:ed|t) alive",
    r"\bbodies\b", r"\bbody (?:of|parts?)\b", r"\bbody\b.*\bfound\b", r"\b(?:find|finds|found)\b.*\b(?:body|bones|dead)\b", r"human remains",
    r"\bgunm[ae]n\b", r"\bshot dead\b", r"\b(?:shot|shootings?)\b.*\b(?:dead|kill\w*|dies)\b", r"\b(?:dead|kill\w*|dies)\b.*\b(?:shot|shootings?)\b",
    r"college shoot", r"after beating", r"beaten to death",
]), re.IGNORECASE)


def candidates(members):
    """Headlines in exactly one section, from {category: [[page id, title, ...], ...]}."""
    rows = [(m[0], m[1], SECTIONS[c]) for c in SECTIONS for m in members[c]]
    df = pd.DataFrame(rows, columns=["id", "title", "section"])
    df = df[~df.id.duplicated(keep=False)]
    df = df.assign(title=df.title.str.replace(r"\s+", " ", regex=True).str.strip())
    df = df[df.title.str.split().str.len() >= 4]
    return df[~df.title.str.lower().duplicated()].reset_index(drop=True)


# Found by reading the sample; the word list misses these.
HARSH_TITLES = {
    "India: Jodhpur police arrests man for 'sacrifice' of four-year-old daughter for Allah",
    "Austrian man kept daughter prisoner in cellar for 24 years",
    "10-year-old boy missing after car gets carjacked",
    "Miami police shoot, kill naked man chewing face of male victim",
    "Two-year-old punished in dryer",
    "Man drives into group of seven schoolchildren in Osaka, Japan",
    "Six more arrests made in search for killer of Rhys Jones",
    "Further arrest made in connection with shooting of Rhys Jones",
    "UK media apparently conflict with Scots law in Mikaeel Kular case",
    "Scottish Justice Secretary 'acutely aware of unusual publicity' in Kular case",
    "Suspect in BTK killings arrested after 25 years in hiding",
    "Couple assaulted, one killed in 'goth clothing' prompted attack",
    "Man attacks people, kills 7 in Akihabara, Tokyo",
    "Christina Grimmie killed by 'infatuated' fan; Orlando police close case",
    "Six people killed in Memphis home",
    "Al-Qaeda releases video of Sudanese hostages",
    "Three dead after setting themselves on fire in Tibet",
    "Man killed over Halloween hat in London, England",
    "British doctor killed while on honeymoon",
    "Federal judge rejects hate crime plea in Arbery killing",
    "Guyana shooting is country's worst in 30 years",
    "Suspect in gay bar attack dies after gunfight with police",
    "Australian man arrested after dragging dead possum behind car",
    "Australian Muslim killed by her hijab in go-carting accident",
}


def is_harsh(title):
    return title in HARSH_TITLES or bool(HARSH.search(title))


def published_on(categories):
    """The ISO date of a published article, or None. Wikinews records it as a category."""
    if "Published" not in categories:
        return None
    for name in categories:
        try:
            return datetime.strptime(name, "%B %d, %Y").date().isoformat()
        except ValueError:
            pass
    return None


def license_on(date):
    """The license of an article published on an ISO date (en.wikinews.org/wiki/Wikinews:Copyright)."""
    if date < "2005-09-25":
        return "Public domain"
    return "CC BY 2.5" if date <= "2024-12-16" else "CC BY 4.0"


def ask(**params):
    """Call the API politely: one request at a time, waiting as long as the site asks."""
    url = API + urllib.parse.urlencode(dict(params, action="query", format="json", formatversion=2))
    for _ in range(6):
        time.sleep(1)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=30) as response:
                reply = json.load(response)
            if "error" in reply:
                raise SystemExit(f"Wikinews said: {reply['error'].get('info')}")
            return reply
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise
            time.sleep(int(error.headers.get("Retry-After") or 10) + 1)
        except OSError:
            time.sleep(5)
    raise SystemExit("Wikinews isn't responding. Run this again later to continue.")


def cached(name, fetch):
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        path.write_text(json.dumps(fetch()), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_members(category):
    out, more = [], {}
    while more is not None:
        reply = ask(list="categorymembers", cmtitle=f"Category:{category}", cmlimit=500,
                    cmnamespace=0, cmprop="ids|title", **more)
        out += [[m["pageid"], m["title"]] for m in reply["query"]["categorymembers"]]
        more = reply.get("continue")
    return out


def fetch_details(ids):
    """{page id: {url, categories}} for up to BATCH articles."""
    out, more = {}, {}
    while more is not None:
        reply = ask(pageids="|".join(map(str, ids)), prop="categories|info", inprop="url", cllimit=500, **more)
        for page in reply["query"]["pages"]:
            entry = out.setdefault(str(page["pageid"]), {"url": "", "categories": []})
            entry["url"] = page.get("fullurl") or entry["url"]
            entry["categories"] += [c["title"].removeprefix("Category:") for c in page.get("categories", [])]
        more = reply.get("continue")
    return out


def main():
    members = {c: cached(f"{c}.json", lambda: fetch_members(c)) for c in SECTIONS}
    df = candidates(members)
    df = df.groupby("section", group_keys=False).sample(frac=1, random_state=0)  # shuffle
    harsh = df.title.map(is_harsh)
    print(f"left out {harsh.sum()} of {len(df)} headlines as too harsh")
    df = df[~harsh].groupby("section").head(PER_SECTION + SPARE).reset_index(drop=True)
    details = cached("details.json", dict)
    missing = [i for i in df.id if str(i) not in details]
    for start in range(0, len(missing), BATCH):
        details |= fetch_details(missing[start:start + BATCH])
        (CACHE / "details.json").write_text(json.dumps(details), encoding="utf-8")
        print(f"{min(start + BATCH, len(missing))} of {len(missing)} new articles checked", flush=True)
    df["url"] = [details[str(i)]["url"] for i in df.id]
    df["date"] = [published_on(details[str(i)]["categories"]) for i in df.id]
    df = df[df.date.notna() & df.url.ne("")].groupby("section").head(PER_SECTION)
    if (df.section.value_counts() < PER_SECTION).any():
        raise SystemExit("Too few usable articles in a section; raise SPARE and run this again.")
    df["license"] = df.date.map(license_on)
    (HERE / "data").mkdir(exist_ok=True)
    df = df[["title", "section", "date", "url", "license"]]
    df.to_csv(HERE / "data/headlines.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(len(df), "headlines from", df.date.min(), "to", df.date.max(), df.license.value_counts().to_dict())


if __name__ == "__main__":
    main()
