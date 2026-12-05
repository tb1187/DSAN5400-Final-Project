"""Offline tests for the presidency loader, using small synthetic pages that mirror the
site's markup (checked against real pages in Nov 2026). No network access."""

import datetime as dt

import pandas as pd
import pytest

from warthemes.loaders.presidency import (
    PresidencyLoader,
    is_sitting_president,
    parse_document,
    parse_search_results,
    sitting_president,
    split_window,
    url_to_filename,
    year_windows,
)

SEARCH_HTML = """
<div class="view-content"><table class="views-table"><thead><tr><th>Date</th></tr></thead><tbody>
<tr>
  <td class="views-field views-field-field-docs-start-date-time-value">Apr 02, 1917</td>
  <td class="views-field views-field-field-docs-person"><a href="/people/president/woodrow-wilson">Woodrow Wilson</a></td>
  <td class="views-field views-field-title"><a href="/documents/address-joint-session-congress">Address to a Joint Session of Congress</a><br>snippet about <strong>war</strong></td>
</tr>
<tr>
  <td class="views-field views-field-field-docs-start-date-time-value">Apr 06, 1917</td>
  <td class="views-field views-field-field-docs-person"><a href="/people/president/woodrow-wilson">Woodrow Wilson</a></td>
  <td class="views-field views-field-title"><a href="/documents/proclamation-1364">Proclamation 1364</a></td>
</tr>
</tbody></table></div>
{pager}
"""
PAGER = '<ul class="pagination"><li class="active"><span>1</span></li><li class="next"><a href="/advanced-search?page=1">next ›</a></li></ul>'

DOC_HTML = """
<div class="field-title"><h3 class="diet-title"><a href="/people/president/george-w-bush">George W. Bush</a></h3></div>
<div class="field-ds-byline"><div class="diet-by-line {role}"><span class="presidential-ordinal-number">43rd</span>
  <span class="job-position">President of the United States:</span></div></div>
<div class="field-ds-doc-title"><h1>Address to the Nation on Iraq</h1></div>
<div class="field-docs-start-date-time"><span property="dc:date" content="2003-03-19T00:00:00+00:00" class="date-display-single">March 19, 2003</span></div>
<div class="field-docs-content">
  <p>My fellow citizens, at this hour, coalition forces are in the early stages. [<i>Applause</i>]</p>
  <p>We will defend our freedom.   (Laughter) We will prevail.</p>
  <p>NOTE: This is an editorial note inside the content.</p>
  <p>May God bless our country.</p>
</div>
<div class="field-docs-footnote"><p>NOTE: The President spoke at 10:16 p.m.</p></div>
<div class="field-prez-document-citation"><p class="ucsbapp_citation">George W. Bush, Address ... https://www.presidency.ucsb.edu/node/213155</p></div>
"""


def test_parse_search_results_rows_and_pagination():
    """Parse search results rows and pagination."""
    rows, has_next = parse_search_results(SEARCH_HTML.format(pager=PAGER))
    assert has_next
    assert len(rows) == 2
    assert rows[0] == {
        "url": "https://www.presidency.ucsb.edu/documents/address-joint-session-congress",
        "title": "Address to a Joint Session of Congress",
        "date": "1917-04-02",
        "president": "Woodrow Wilson",
    }
    _, has_next = parse_search_results(SEARCH_HTML.format(pager=""))
    assert not has_next


def test_parse_search_results_empty_page():
    """Parse search results empty page."""
    rows, has_next = parse_search_results("<div class='view-empty'>No results</div>")
    assert rows == [] and not has_next


def test_parse_document_text_cleaning_and_metadata():
    """Parse document text cleaning and metadata."""
    meta = parse_document(DOC_HTML.format(role="president"))
    assert meta["node_id"] == "213155"
    assert meta["ordinal"] == 43 and meta["is_president"]
    assert meta["date"] == dt.date(2003, 3, 19)
    assert meta["title"] == "Address to the Nation on Iraq"
    text = meta["text"]
    assert "Applause" not in text and "Laughter" not in text
    assert "NOTE:" not in text and "10:16" not in text  # footnote is outside content
    assert text.split("\n\n") == [
        "My fellow citizens, at this hour, coalition forces are in the early stages.",
        "We will defend our freedom. We will prevail.",
        "May God bless our country.",
    ]


def test_parse_document_requires_content():
    """parse_document() raises an error for a page with no speech text."""
    with pytest.raises(ValueError):
        parse_document("<html><body>nothing here</body></html>")


def test_parse_to_document_builds_valid_document(tmp_path):
    """Parse to document builds valid document."""
    loader = PresidencyLoader(raw_dir=tmp_path)
    doc = loader.parse_to_document(
        DOC_HTML.format(role="president"), "https://www.presidency.ucsb.edu/documents/x", "iraq_afghanistan"
    )
    assert doc.doc_id == "presidency_213155"  # node id only: doesn't reveal speaker/year
    assert doc.party == "republican" and doc.genre == "speech" and doc.year == 2003


def test_non_presidential_document_skipped(tmp_path):
    """A page whose speaker is not the sitting president gives no Document."""
    loader = PresidencyLoader(raw_dir=tmp_path)
    assert loader.parse_to_document(DOC_HTML.format(role="vice-president"), "u", "wwi") is None


def test_year_windows():
    """year_windows() splits a date range into calendar-year windows."""
    w = year_windows(dt.date(1917, 1, 1), dt.date(1919, 6, 30))
    assert w == [
        (dt.date(1917, 1, 1), dt.date(1917, 12, 31)),
        (dt.date(1918, 1, 1), dt.date(1918, 12, 31)),
        (dt.date(1919, 1, 1), dt.date(1919, 6, 30)),
    ]


def test_url_to_filename():
    """url_to_filename() uses the last part of the URL as the cache file name."""
    assert (
        url_to_filename("https://www.presidency.ucsb.edu/documents/address-the-nation-iraq-0")
        == "address-the-nation-iraq-0.html"
    )


def write_candidates(loader, rows):
    """Write `rows` as the loader's candidates.csv."""
    pd.DataFrame(rows, columns=["url", "title", "date", "president", "conflict", "include", "notes"]).to_csv(
        loader.candidates_path, index=False
    )


def test_select_tops_up_without_overriding_decisions(tmp_path):
    """Select tops up without overriding decisions."""
    loader = PresidencyLoader(raw_dir=tmp_path)
    write_candidates(
        loader,
        [
            ["u1", "Address to the Nation", "1917-01-01", "W", "wwi", "1", "manual"],
            ["u2", "Remarks at a Dinner", "1917-01-02", "W", "wwi", "0", "manual"],
            ["u3", "Remarks at a Rally", "1917-01-03", "W", "wwi", "", ""],
            ["u4", "Special Message to Congress", "1917-01-04", "W", "wwi", "", ""],
            ["u5", "Remarks at a Lunch", "1917-01-05", "W", "wwi", "", ""],
        ],
    )
    df = loader.select(per_conflict=2).set_index("url")
    assert df.loc["u1", "include"] == "1" and df.loc["u2", "include"] == "0"  # untouched
    assert df.loc["u4", "include"] == "1"  # priority title wins
    assert (df["include"] == "1").sum() == 2


def test_select_ranking_major_then_topical_and_demotes_boilerplate(tmp_path):
    """Select ranking major then topical and demotes boilerplate."""
    loader = PresidencyLoader(raw_dir=tmp_path)
    write_candidates(
        loader,
        [
            [
                "u1",
                "Message to Congress on War Housing",
                "1942-01-01",
                "F",
                "wwii",
                "",
                "",
            ],  # war term but demoted
            ["u2", "Fireside Chat.", "1942-01-02", "F", "wwii", "", ""],  # major
            [
                "u3",
                "Address to Congress Requesting a Declaration of War with Japan",
                "1942-01-03",
                "F",
                "wwii",
                "",
                "",
            ],  # major + topical
            ["u4", "Remarks on Japan", "1942-01-04", "F", "wwii", "", ""],  # topical only
            ["u5", "Remarks at a Dinner", "1942-01-05", "F", "wwii", "", ""],
        ],
    )
    df = loader.select(per_conflict=3).set_index("url")
    assert set(df.index[df.include == "1"]) == {"u2", "u3", "u4"}


def test_title_terms_dont_match_other_wars(tmp_path):
    """Title terms dont match other wars."""
    loader = PresidencyLoader(raw_dir=tmp_path)
    write_candidates(
        loader,
        [
            [
                "u1",
                "Remarks at the Korean War Veterans Memorial",
                "2013-07-27",
                "O",
                "iraq_afghanistan",
                "",
                "",
            ],
            ["u2", "Remarks on the Situation in Afghanistan", "2013-07-28", "O", "iraq_afghanistan", "", ""],
        ],
    )
    df = loader.select(per_conflict=1).set_index("url")
    assert df.loc["u2", "include"] == "1"


def test_reset_auto_selected_keeps_hand_decisions(tmp_path):
    """Reset auto selected keeps hand decisions."""
    loader = PresidencyLoader(raw_dir=tmp_path)
    write_candidates(
        loader,
        [
            ["u1", "A", "1917-01-01", "W", "wwi", "1", "auto-selected"],
            ["u2", "B", "1917-01-02", "W", "wwi", "1", "hand pick"],
        ],
    )
    assert loader.reset_auto_selected() == 1
    df = loader.read_candidates().set_index("url")
    assert df.loc["u1", "include"] == "" and df.loc["u2", "include"] == "1"


def test_merge_keeps_human_decisions_and_refreshes_auto_ones(tmp_path):
    """Merge keeps human decisions and refreshes auto ones."""
    loader = PresidencyLoader(raw_dir=tmp_path)
    write_candidates(
        loader,
        [
            ["u1", "A", "1917-01-01", "W", "wwi", "1", "keep me"],  # human: keep
            ["u2", "B", "1917-01-02", "W", "wwi", "0", "auto-excluded: toast"],  # auto: refresh
            ["u3", "C", "1917-01-03", "X", "wwi", "", ""],  # blank: refresh
        ],
    )
    row = lambda u, inc, notes: {
        "url": u,
        "title": "t",
        "date": "1917-01-01",
        "president": "W",
        "conflict": "wwi",
        "include": inc,
        "notes": notes,
    }
    new = pd.DataFrame(
        [
            row("u1", "", ""),
            row("u2", "", ""),  # toast rule was removed
            row("u3", "0", "auto-excluded: not sitting president (X)"),
            row("u4", "", ""),  # brand new
        ]
    )
    m = loader._merge_candidates(new).set_index("url")
    assert (m.loc["u1", "include"], m.loc["u1", "notes"]) == ("1", "keep me")
    assert m.loc["u2", "include"] == "" and m.loc["u3", "include"] == "0"
    assert "u4" in m.index and len(m) == 4


@pytest.mark.parametrize(
    "name,date,expected",
    [
        ("Woodrow Wilson", "1917-04-02", True),
        ("Lyndon B. Johnson", "1963-11-22", True),  # took office that day
        ("John F. Kennedy", "1963-11-22", False),
        ("George Bush", "1991-01-16", True),
        ("George W. Bush", "1991-01-16", False),
        ("Laura Bush", "2003-03-19", False),
        ("Ronald Reagan", "1967-05-01", False),  # governor, not president
        ("Donald J. Trump (1st Term)", "2019-06-01", True),
        ("Joseph R. Biden, Jr.", "2021-08-31", True),
        ("Wendell Willkie", "1940-10-01", False),
    ],
)
def test_is_sitting_president(name, date, expected):
    """is_sitting_president() is True only for the president in office on that date."""
    assert is_sitting_president(name, date) is expected


def test_sitting_president_before_table_is_none():
    """Sitting president before table is none."""
    assert sitting_president("1850-01-01") is None


def test_split_window_covers_range_without_overlap():
    """Split window covers range without overlap."""
    a, b = split_window(dt.date(2003, 1, 1), dt.date(2003, 12, 31))
    assert a[0] == dt.date(2003, 1, 1) and b[1] == dt.date(2003, 12, 31)
    assert b[0] - a[1] == dt.timedelta(days=1)


def test_select_stratified_by_president(tmp_path):
    """select(stratify='president') spreads picks evenly across presidents and keeps manual picks."""
    loader = PresidencyLoader(raw_dir=tmp_path)
    rows = [
        [f"a{i}", f"Remarks {i}", f"2002-01-{i + 1:02d}", "George W. Bush", "iraq_afghanistan", "", ""]
        for i in range(20)
    ]
    rows += [
        [f"b{i}", f"Remarks {i}", f"2010-01-{i + 1:02d}", "Barack Obama", "iraq_afghanistan", "", ""]
        for i in range(20)
    ]
    rows += [
        ["c0", "Remarks", "2021-03-01", "Joseph R. Biden, Jr.", "iraq_afghanistan", "", ""]
    ]  # only 1 available
    rows += [["a99", "Manual pick", "2002-02-01", "George W. Bush", "iraq_afghanistan", "1", "manual"]]
    write_candidates(loader, rows)
    df = loader.select(per_conflict=10, stratify="president")
    counts = df[df.include == "1"]["president"].value_counts().to_dict()
    # Biden gets his only candidate; the rest is split evenly, counting the manual Bush pick
    assert counts == {"George W. Bush": 4, "Barack Obama": 5, "Joseph R. Biden, Jr.": 1} or counts == {
        "George W. Bush": 5,
        "Barack Obama": 4,
        "Joseph R. Biden, Jr.": 1,
    }
    assert sum(counts.values()) == 10


def test_ordinal_from_plain_byline_text():
    """Ordinal from plain byline text."""
    html = DOC_HTML.format(role="president").replace(
        '<div class="diet-by-line president"><span class="presidential-ordinal-number">43rd</span>\n  <span class="job-position">President of the United States:</span></div>',
        '<div class="diet-by-line president">46th President of the United States: 2021\u20142025</div>',
    )
    assert "presidential-ordinal-number" not in html
    assert parse_document(html)["ordinal"] == 46
