"""Loader for The American Presidency Project (presidency.ucsb.edu).

Three steps, because choosing WHICH speeches to include is a research decision that should
be reviewed by a person and reproducible:

1. discover  Search the site per conflict (config/presidency_queries.yaml) and write
             data/raw/presidency/candidates.csv. Titles matching exclude patterns get
             include=0; everything else is left blank for review.
2. select    (optional) Fill blank `include` cells so each conflict has a target number of
             speeches, preferring major addresses. Mark rows by hand to override.
3. download  Fetch every include=1 page into data/raw/presidency/html/ (cached; reruns skip
             files that exist). Called by scripts/01_collect.py.

Then load() parses the cached HTML into Documents.

    python -m warthemes.loaders.presidency discover
    python -m warthemes.loaders.presidency select --per-conflict 40
    python -m warthemes.loaders.presidency download
    python scripts/01_collect.py presidency --no-download

Site etiquette: robots.txt sets Crawl-delay: 10, so every request waits >= 10 s. Discovery
takes a few minutes; downloading 300 speeches takes about 50 minutes, but only once.
Cite the APP in the write-up (Gerhard Peters and John T. Woolley, The American Presidency Project).
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import random
import re
import time
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
import yaml
from bs4 import BeautifulSoup

from .. import CONFIG_DIR
from ..log import setup_logging
from ..schema import Document
from .base import Loader, clean_text, count_words

logger = logging.getLogger("warthemes.loaders.presidency")  # not __name__: it is "__main__" under python -m

BASE_URL = "https://www.presidency.ucsb.edu"
SEARCH_URL = f"{BASE_URL}/advanced-search"
USER_AGENT = "warthemes-research/0.1 (academic course project; respects crawl-delay)"
CRAWL_DELAY_S = 10.0
RESULTS_PER_PAGE = 100

CANDIDATE_COLUMNS = ["url", "title", "date", "president", "conflict", "include", "notes"]

# Party by presidential ordinal (the "28th" in each document's byline). Ordinals are
# unambiguous, unlike display names. Pre-1828 parties and the 1864 National Union ticket
# don't map onto the enum cleanly; see notes.
PARTY_BY_ORDINAL: dict[int, str] = {
    1: "other",
    2: "other",
    3: "other",
    4: "other",
    5: "other",
    6: "other",
    7: "democratic",
    8: "democratic",
    9: "whig",
    10: "whig",
    11: "democratic",
    12: "whig",
    13: "whig",
    14: "democratic",
    15: "democratic",
    16: "republican",
    17: "democratic",  # Andrew Johnson: a Democrat elected on the National Union ticket
    18: "republican",
    19: "republican",
    20: "republican",
    21: "republican",
    22: "democratic",
    23: "republican",
    24: "democratic",
    25: "republican",
    26: "republican",
    27: "republican",
    28: "democratic",
    29: "republican",
    30: "republican",
    31: "republican",
    32: "democratic",
    33: "democratic",
    34: "republican",
    35: "democratic",
    36: "democratic",
    37: "republican",
    38: "republican",
    39: "democratic",
    40: "republican",
    41: "republican",
    42: "democratic",
    43: "republican",
    44: "democratic",
    45: "republican",
    46: "democratic",
    47: "republican",
}

# Sitting presidents by start of term, using the site's display names. Used at discovery to
# drop candidates, first ladies, and ex-presidents who appear in search results.
# Covers 1861 onward (the study period); extend if you add earlier conflicts.
PRESIDENTS_BY_START: list[tuple[str, str]] = [
    ("1861-03-04", "Abraham Lincoln"),
    ("1865-04-15", "Andrew Johnson"),
    ("1869-03-04", "Ulysses S. Grant"),
    ("1877-03-04", "Rutherford B. Hayes"),
    ("1881-03-04", "James A. Garfield"),
    ("1881-09-19", "Chester A. Arthur"),
    ("1885-03-04", "Grover Cleveland"),
    ("1889-03-04", "Benjamin Harrison"),
    ("1893-03-04", "Grover Cleveland"),
    ("1897-03-04", "William McKinley"),
    ("1901-09-14", "Theodore Roosevelt"),
    ("1909-03-04", "William Howard Taft"),
    ("1913-03-04", "Woodrow Wilson"),
    ("1921-03-04", "Warren G. Harding"),
    ("1923-08-02", "Calvin Coolidge"),
    ("1929-03-04", "Herbert Hoover"),
    ("1933-03-04", "Franklin D. Roosevelt"),
    ("1945-04-12", "Harry S Truman"),
    ("1953-01-20", "Dwight D. Eisenhower"),
    ("1961-01-20", "John F. Kennedy"),
    ("1963-11-22", "Lyndon B. Johnson"),
    ("1969-01-20", "Richard Nixon"),
    ("1974-08-09", "Gerald R. Ford"),
    ("1977-01-20", "Jimmy Carter"),
    ("1981-01-20", "Ronald Reagan"),
    ("1989-01-20", "George Bush"),
    ("1993-01-20", "William J. Clinton"),
    ("2001-01-20", "George W. Bush"),
    ("2009-01-20", "Barack Obama"),
    ("2017-01-20", "Donald J. Trump"),
    ("2021-01-20", "Joseph R. Biden, Jr."),
    ("2025-01-20", "Donald J. Trump"),
]


def sitting_president(date: str) -> str | None:
    """Display name of the president in office on an ISO date (inauguration day counts
    for the incoming president)."""
    current = None
    for start, name in PRESIDENTS_BY_START:
        if date >= start:
            current = name
        else:
            break
    return current


def is_sitting_president(name: str, date: str) -> bool:
    # the site adds suffixes like "Donald J. Trump (1st Term)"
    """True if `name` was the sitting president on `date`."""
    base = re.sub(r"\s*\(.*?\)\s*$", "", name).strip()
    return base == sitting_president(date)


# Stage directions in transcripts. Removed so "[Applause]" doesn't become a feature.
_STAGE_RE = re.compile(
    # \s* inside the brackets: get_text(" ") adds spaces around tags like [<i>Applause</i>]
    r"\s*[\[(]\s*(?:applause|laughter|cheers|cheering|booing|boos|inaudible|audience[^\])]*|"
    r"the audience[^\])]*|music[^\])]*|pause)\s*[\])]",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------


class PoliteSession:
    """requests.Session that waits CRAWL_DELAY_S between requests and retries on 429/5xx."""

    def __init__(self, delay: float = CRAWL_DELAY_S, max_retries: int = 3):
        """Set the delay between requests, the retry count and the User-Agent."""
        self.delay, self.max_retries = delay, max_retries
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._last = 0.0

    def get(self, url: str, **kwargs) -> requests.Response:
        """GET `url` after the crawl delay; retry on 429 and 5xx with a longer wait."""
        for attempt in range(self.max_retries + 1):
            wait = self._last + self.delay - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            resp = self.session.get(url, timeout=60, **kwargs)
            if (resp.status_code == 429 or resp.status_code >= 500) and attempt < self.max_retries:
                time.sleep(self.delay * 2 ** (attempt + 1))
                continue
            resp.raise_for_status()
            return resp
        raise RuntimeError("unreachable")


# --------------------------------------------------------------------------------------
# Parsing (pure functions; tested without network)
# --------------------------------------------------------------------------------------


def parse_search_results(html: str) -> tuple[list[dict], bool]:
    """Rows from an advanced-search results page, and whether a next page exists."""
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    table = soup.select_one("table.views-table")
    if table is not None:
        for tr in table.select("tbody tr"):
            date_td = tr.select_one("td.views-field-field-docs-start-date-time-value")
            person_td = tr.select_one("td.views-field-field-docs-person")
            link = tr.select_one("td.views-field-title a[href^='/documents/']")
            if not (date_td and link):
                continue
            rows.append(
                {
                    "url": urljoin(BASE_URL, link["href"]),
                    "title": link.get_text(" ", strip=True),
                    "date": dt.datetime.strptime(date_td.get_text(strip=True), "%b %d, %Y")
                    .date()
                    .isoformat(),
                    "president": person_td.get_text(" ", strip=True) if person_td else "",
                }
            )
    has_next = soup.select_one("ul.pagination li.next a, li.pager-next a") is not None
    return rows, has_next


def parse_document(html: str, url: str = "") -> dict:
    """Extract text and metadata from a /documents/ page.

    Returns dict with: node_id, title, speaker, ordinal, is_president, date, text.
    Raises ValueError if the page lacks the expected structure.
    """
    soup = BeautifulSoup(html, "html.parser")

    content = soup.select_one("div.field-docs-content")
    if content is None:
        raise ValueError(f"no div.field-docs-content in {url or 'page'}")

    paragraphs = []
    for p in content.find_all("p"):
        para = _STAGE_RE.sub("", p.get_text(" ", strip=True))
        para = re.sub(r"\s+", " ", para).strip()
        if not para or para.startswith("NOTE:"):
            continue
        paragraphs.append(para)
    if not paragraphs:  # some old documents have bare text without <p>
        paragraphs = [re.sub(r"\s+", " ", _STAGE_RE.sub("", content.get_text(" ", strip=True)))]
    text = clean_text("\n\n".join(paragraphs))  # blank lines = paragraph breaks for segmentation

    title_el = soup.select_one("div.field-ds-doc-title h1")
    speaker_el = soup.select_one("h3.diet-title")
    byline = soup.select_one("div.diet-by-line")
    ordinal_el = soup.select_one("span.presidential-ordinal-number")
    date_el = soup.select_one("div.field-docs-start-date-time span[content]")

    citation = soup.select_one("p.ucsbapp_citation")
    node = re.search(r"/node/(\d+)", citation.get_text() if citation else html)
    if node is None:
        raise ValueError(f"no node id found in {url or 'page'}")

    # usually <span class="presidential-ordinal-number">28th</span>, but some pages (e.g. Biden)
    # put it as plain byline text: "46th President of the United States: 2021-2025"
    ordinal = None
    ordinal_src = ordinal_el if ordinal_el is not None else byline
    if ordinal_src is not None:
        m = re.match(r"\s*(\d+)(?:st|nd|rd|th)\b", ordinal_src.get_text(" ", strip=True))
        ordinal = int(m.group(1)) if m else None

    date = None
    if date_el is not None:
        date = dt.date.fromisoformat(date_el["content"][:10])

    return {
        "node_id": node.group(1),
        "title": title_el.get_text(" ", strip=True) if title_el else "",
        "speaker": speaker_el.get_text(" ", strip=True) if speaker_el else None,
        "ordinal": ordinal,
        "is_president": bool(byline and "president" in (byline.get("class") or [])),
        "date": date,
        "text": text,
    }


def url_to_filename(url: str) -> str:
    """Cache filename for a document URL (the site's slug is unique)."""
    slug = urlparse(url).path.rstrip("/").split("/")[-1]
    return re.sub(r"[^a-zA-Z0-9_-]", "_", slug) + ".html"


def split_window(start: dt.date, end: dt.date) -> list[tuple[dt.date, dt.date]]:
    """Halve a date window (used when a window has more results than the page cap)."""
    mid = start + (end - start) // 2
    return [(start, mid), (mid + dt.timedelta(days=1), end)]


def year_windows(start: dt.date, end: dt.date) -> list[tuple[dt.date, dt.date]]:
    """Split [start, end] into calendar-year windows."""
    windows, cur = [], start
    while cur <= end:
        stop = min(dt.date(cur.year, 12, 31), end)
        windows.append((cur, stop))
        cur = dt.date(cur.year + 1, 1, 1)
    return windows


# --------------------------------------------------------------------------------------
# Loader
# --------------------------------------------------------------------------------------


class PresidencyLoader(Loader):
    """Loader for The American Presidency Project: discover, select, download and parse speeches."""

    source = "presidency"

    def __init__(self, raw_dir: Path | None = None, queries_path: Path | None = None):
        """Set the HTML cache, candidates.csv path and search queries."""
        super().__init__(raw_dir)
        self.html_dir = self.raw_dir / "html"
        self.candidates_path = self.raw_dir / "candidates.csv"
        self.queries = yaml.safe_load(
            Path(queries_path or CONFIG_DIR / "presidency_queries.yaml").read_text()
        )
        self._http: PoliteSession | None = None

    @property
    def http(self) -> PoliteSession:
        """The HTTP session, made on first use."""
        if self._http is None:
            self._http = PoliteSession()
        return self._http

    # ---- step 1: discover ---------------------------------------------------------

    def discover(self, conflicts: list[str] | None = None) -> pd.DataFrame:
        """Search each conflict's date range; merge into candidates.csv without
        overwriting existing `include`/`notes` decisions."""
        q = self.queries
        exclude = [re.compile(p, re.IGNORECASE) for p in q["exclude_title_patterns"]]
        found: list[dict] = []

        for conflict, spec in q["conflicts"].items():
            if conflicts and conflict not in conflicts:
                continue
            start = dt.datetime.strptime(spec["from"], "%m-%d-%Y").date()
            end = dt.datetime.strptime(spec["to"], "%m-%d-%Y").date()
            rows = []
            for w_start, w_end in year_windows(start, end):
                rows += self._search_window(spec["any_terms"], w_start, w_end)
            for r in rows:
                r["conflict"] = conflict
                r["include"], r["notes"] = "", ""
                hit = next((p.pattern for p in exclude if p.search(r["title"])), None)
                if not is_sitting_president(r["president"], r["date"]):
                    r["include"], r["notes"] = "0", f"auto-excluded: not sitting president ({r['president']})"
                elif hit:
                    r["include"], r["notes"] = "0", f"auto-excluded: {hit}"
            found.extend(rows)
            logger.info(f"[discover] {conflict}: {len(rows)} results")

        new = pd.DataFrame(found, columns=CANDIDATE_COLUMNS).drop_duplicates("url")
        merged = self._merge_candidates(new)
        merged.to_csv(self.candidates_path, index=False)
        logger.info(f"[discover] wrote {len(merged)} candidates -> {self.candidates_path}")
        return merged

    def _search_window(self, terms: str, start: dt.date, end: dt.date, min_days: int = 14) -> list[dict]:
        """All results in [start, end]. If the window has more results than
        max_pages_per_year pages, halve it and recurse, so busy periods are fully covered
        instead of being cut off partway through (results come back in date order)."""
        max_pages = self.queries["max_pages_per_year"]
        rows: list[dict] = []
        for page in range(max_pages):
            params = {
                "field-keywords": "",
                "field-keywords2": terms,
                "field-keywords3": "",
                "from[date]": start.strftime("%m-%d-%Y"),
                "to[date]": end.strftime("%m-%d-%Y"),
                "category2[]": list(self.queries["categories"]),
                "items_per_page": RESULTS_PER_PAGE,
                "page": page,
            }
            page_rows, has_next = parse_search_results(self.http.get(SEARCH_URL, params=params).text)
            rows += page_rows
            if not has_next:
                return rows
        if (end - start).days < min_days:
            logger.warning(f"{start}..{end} still over the cap; some results not fetched")
            return rows
        logger.info(f"[split] {start}..{end} over the cap; splitting")
        return [r for s, e in split_window(start, end) for r in self._search_window(terms, s, e, min_days)]

    def _merge_candidates(self, new: pd.DataFrame) -> pd.DataFrame:
        """Merge freshly discovered rows into the existing candidates.csv.

        Human decisions are preserved: any row whose include is set and whose notes don't
        start with "auto-excluded" keeps its include/notes. Blank and auto-excluded rows take
        the fresh values, so changes to exclusion rules apply on rerun."""
        new = new.astype({"include": str}).set_index("url")
        if not self.candidates_path.exists():
            out = new.reset_index()
        else:
            old = self.read_candidates().set_index("url")
            decided = (old["include"] != "") & ~old["notes"].str.startswith("auto-excluded")
            refresh = old.index[~decided].intersection(new.index)
            old.loc[refresh, ["include", "notes"]] = new.loc[refresh, ["include", "notes"]]
            out = pd.concat([old, new.loc[~new.index.isin(old.index)]]).reset_index()
        return out[CANDIDATE_COLUMNS].sort_values(["conflict", "date"]).reset_index(drop=True)

    def read_candidates(self) -> pd.DataFrame:
        """Read candidates.csv as strings; raise an error if discover has not run."""
        if not self.candidates_path.exists():
            raise FileNotFoundError(
                f"{self.candidates_path} not found; run "
                "`python -m warthemes.loaders.presidency discover` first"
            )
        return pd.read_csv(self.candidates_path, dtype=str, keep_default_na=False)

    # ---- step 2: select -----------------------------------------------------------

    def select(self, per_conflict: int, seed: int = 42, stratify: str | None = None) -> pd.DataFrame:
        """Top up each conflict to `per_conflict` included speeches by filling BLANK
        include cells. Never changes a 0 or 1 already set.

        Ranking by title score (random order within a score):
          +2 major address (priority_title_patterns)
          +1 names this conflict (the conflict's title_terms, falling back to any_terms)
          -3 routine/administrative (deprioritize_title_patterns)

        stratify="president": spread picks evenly across the presidents in each conflict
        (round-robin, giving the next pick to whoever has fewest included so far, ties going to
        the earlier president). A president with too few candidates gets all of them and
        the rest is spread over the others."""
        df = self.read_candidates()
        priority = [re.compile(p, re.IGNORECASE) for p in self.queries["priority_title_patterns"]]
        demote = [re.compile(p, re.IGNORECASE) for p in self.queries.get("deprioritize_title_patterns", [])]
        rng = random.Random(seed)

        for conflict, group in df.groupby("conflict"):
            have = int((group["include"] == "1").sum())
            need = per_conflict - have
            blank = group[group["include"] == ""]
            if need <= 0 or blank.empty:
                logger.info(f"[select] {conflict}: {have} included, nothing to add")
                continue
            spec = self.queries["conflicts"].get(conflict, {})
            terms = (spec.get("title_terms") or spec.get("any_terms", "")).split()
            # case-sensitive on purpose: "Union" (the nation) vs "union" (labor), "Maine" vs "main"
            term_re = re.compile(r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b") if terms else None

            def score(title: str) -> int:  # called only within this loop iteration
                """Score a title: +2 major address, +1 names the conflict, -3 routine."""
                return (
                    (2 if any(p.search(title) for p in priority) else 0)
                    + (1 if term_re and term_re.search(title) else 0)  # noqa: B023
                    - (3 if any(p.search(title) for p in demote) else 0)
                )

            ranked = sorted(blank.index, key=lambda i: (-score(blank.at[i, "title"]), rng.random()))
            if stratify == "president":
                chosen = _round_robin(ranked, group, need)
            elif stratify is None:
                chosen = ranked[:need]
            else:
                raise ValueError(f"unsupported stratify={stratify!r}; use 'president' or None")
            df.loc[chosen, "include"] = "1"
            df.loc[chosen, "notes"] = "auto-selected"
            n_major = sum(score(df.at[i, "title"]) >= 2 for i in chosen)
            logger.info(
                f"[select] {conflict}: {have} -> {have + len(chosen)} included ({n_major} major addresses)"
            )
            if stratify:
                counts = df.loc[group.index].query("include == '1'")["president"].value_counts()
                logger.info("  %s", ", ".join(f"{k}: {v}" for k, v in counts.items()))

        df.to_csv(self.candidates_path, index=False)
        return df

    def reset_auto_selected(self) -> int:
        """Blank out rows that `select` picked (notes == "auto-selected"); hand decisions stay."""
        df = self.read_candidates()
        mask = df["notes"] == "auto-selected"
        df.loc[mask, ["include", "notes"]] = ""
        df.to_csv(self.candidates_path, index=False)
        logger.info(f"[select] cleared {int(mask.sum())} auto-selected rows")
        return int(mask.sum())

    # ---- step 3: download (called by scripts/01_collect.py) -------------------------

    def download(self) -> None:
        """Download each include=1 page that is not in the HTML cache yet."""
        if not self.candidates_path.exists():
            logger.warning("no candidates.csv yet; run discover (and select) first")
            return
        todo = self.read_candidates().query("include == '1'")
        self.html_dir.mkdir(parents=True, exist_ok=True)
        missing = [u for u in todo["url"] if not (self.html_dir / url_to_filename(u)).exists()]
        logger.info(
            f"{len(todo)} included, {len(missing)} to download (~{len(missing) * CRAWL_DELAY_S / 60:.0f} min)"
        )
        for i, url in enumerate(missing, 1):
            try:
                html = self.http.get(url).text
            except requests.RequestException as e:
                logger.warning(f"{url}: {e}")
                continue
            (self.html_dir / url_to_filename(url)).write_text(html, encoding="utf-8")
            if i % 25 == 0:
                logger.info(f"{i}/{len(missing)}")

    # ---- parse ----------------------------------------------------------------------

    def load(self) -> Iterator[Document]:
        """Parse each downloaded include=1 page into a Document."""
        todo = self.read_candidates().query("include == '1'")
        missing = [u for u in todo["url"] if not (self.html_dir / url_to_filename(u)).exists()]
        if missing:
            logger.warning(
                f"{len(missing)} of {len(todo)} included pages aren't downloaded "
                f"(e.g. {missing[0]}); run `python -m warthemes.loaders.presidency download`"
            )
        for row in todo.itertuples():
            path = self.html_dir / url_to_filename(row.url)
            if not path.exists():
                continue
            try:
                doc = self.parse_to_document(path.read_text(encoding="utf-8"), row.url, row.conflict)
            except ValueError as e:
                logger.warning(f"{row.url}: {e}")
                continue
            if doc is not None:
                yield doc

    def parse_to_document(self, html: str, url: str, conflict: str) -> Document | None:
        """Parse one speech page into a Document, or None if it is not usable."""
        meta = parse_document(html, url)
        if not meta["is_president"]:
            logger.warning(f"not a presidential document: {url}")
            return None
        if meta["date"] is None:
            raise ValueError("no date on page")
        n_words = count_words(meta["text"])
        if n_words == 0:
            raise ValueError("empty text")
        return Document(
            # node id only: unique, stable, and keeps passage_ids from revealing
            # speaker or year to annotators
            doc_id=f"{self.source}_{meta['node_id']}",
            title=meta["title"],
            author=meta["speaker"],
            party=PARTY_BY_ORDINAL.get(meta["ordinal"]) if meta["ordinal"] else None,
            genre="speech",
            conflict=conflict,
            year=meta["date"].year,
            date=meta["date"],
            source=self.source,
            source_url=url,
            rights="public_domain",
            text=meta["text"],
            n_words=n_words,
        )


def _round_robin(ranked: list, group: pd.DataFrame, need: int) -> list:
    """Pick `need` rows from `ranked` (best first), balancing across group["president"].
    Counts start from rows already included, so manual picks are taken into account."""
    queues: dict[str, list] = {}
    for i in ranked:
        queues.setdefault(group.at[i, "president"], []).append(i)
    order = list(group.sort_values("date")["president"].drop_duplicates())  # chronological
    counts = {p: int(((group["president"] == p) & (group["include"] == "1")).sum()) for p in order}
    chosen: list = []
    while len(chosen) < need:
        available = [p for p in order if queues.get(p)]
        if not available:
            break
        p = min(available, key=lambda name: (counts[name], order.index(name)))
        chosen.append(queues[p].pop(0))
        counts[p] += 1
    return chosen


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def main() -> None:
    """Command-line interface: discover, select, download and status."""
    setup_logging()
    ap = argparse.ArgumentParser(prog="python -m warthemes.loaders.presidency")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("discover", help="search the site and write candidates.csv")
    d.add_argument("--conflicts", nargs="*", help="limit to these conflicts")
    s = sub.add_parser("select", help="fill blank include cells up to a per-conflict target")
    s.add_argument("--per-conflict", type=int, required=True)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--stratify", choices=["president"], help="balance picks across presidents")
    s.add_argument(
        "--reset-auto",
        action="store_true",
        help="clear previous auto-selected picks first (hand-set 0/1 are kept)",
    )
    sub.add_parser("download", help="fetch include=1 pages into the HTML cache")
    sub.add_parser("status", help="show included/excluded/blank counts per conflict")
    args = ap.parse_args()

    loader = PresidencyLoader()
    if args.cmd == "discover":
        loader.discover(args.conflicts)
    elif args.cmd == "select":
        if args.reset_auto:
            loader.reset_auto_selected()
        loader.select(args.per_conflict, args.seed, args.stratify)
    elif args.cmd == "download":
        loader.download()
    elif args.cmd == "status":
        df = loader.read_candidates()
        df["include"] = df["include"].replace({"": "blank", "0": "excluded", "1": "included"})
        logger.info("\n%s", pd.crosstab(df["conflict"], df["include"], margins=True))


if __name__ == "__main__":
    main()
