"""
Index membership with join dates, from public sources.

Why: a stock that joined an index AFTER a big run-up must not be treated as "in the index"
before it joined. Using only today's members for all of history silently does that.

Currently supported: S&P 500 (the "Date added" column of Wikipedia's constituents table).
This removes the "joined after winning" part of survivorship bias. It does not include
companies that LEFT the index (the table lists current members only); for that, import a full
membership history CSV with `learntrade universe import --date-column`.
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone

import httpx

UTC = timezone.utc
_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

SUPPORTED = {
    "SP500": ("XNYS", "S&P 500"),
    # NSE publishes today's members only (no join dates), so these are "today's list".
    "NIFTY500": ("XNSE", "Nifty 500"),
    "NIFTY100": ("XNSE", "Nifty 100"),
    "NIFTYMIDCAP150": ("XNSE", "Nifty Midcap 150"),
    "NIFTYSMALLCAP250": ("XNSE", "Nifty Smallcap 250"),
}
# The index each market's model learns from by default: broad, covering large, mid and (for
# India) small companies, so almost any listed stock looks like something the model has seen.
MODEL_INDEX: dict[str, str] = {"XNSE": "NIFTY500", "XNYS": "SP500"}
_NSE_FILES = {
    "NIFTY500": "ind_nifty500list.csv", "NIFTY100": "ind_nifty100list.csv",
    "NIFTYMIDCAP150": "ind_niftymidcap150list.csv", "NIFTYSMALLCAP250": "ind_niftysmallcap250list.csv",
}
_NSE_URL = "https://nsearchives.nseindia.com/content/indices/{file}"


def parse_nse_index_csv(text: str) -> list[tuple[str, datetime | None]]:
    """NSE index constituents CSV (Company Name, Industry, Symbol, Series, ISIN Code)."""
    import csv
    import io
    rows = list(csv.DictReader(io.StringIO(text.lstrip("\ufeff"))))
    if not rows or "Symbol" not in rows[0]:
        raise ValueError("Unexpected NSE index file (no Symbol column); the format may have changed.")
    return [(r["Symbol"].strip().upper(), None) for r in rows if (r.get("Symbol") or "").strip()]


def _cells(row_html: str) -> list[str]:
    cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row_html, re.S)
    return [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in cells]


def parse_sp500_table(page_html: str) -> list[tuple[str, datetime | None]]:
    """[(symbol, date_added_or_None)] from the page's constituents table."""
    m = re.search(r'<table[^>]*id="constituents"', page_html)
    if not m:
        raise ValueError("Could not find the constituents table (the page layout may have changed).")
    end = page_html.find("</table>", m.start())
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", page_html[m.start():end], re.S)
    header = _cells(rows[0])
    try:
        i_sym, i_add = header.index("Symbol"), header.index("Date added")
    except ValueError as exc:
        raise ValueError(f"Unexpected table columns: {header}") from exc
    out: list[tuple[str, datetime | None]] = []
    for r in rows[1:]:
        c = _cells(r)
        if len(c) <= max(i_sym, i_add) or not c[i_sym]:
            continue
        added = None
        # Dates look like 1957-03-04; some have footnote suffixes ("2017-07-26 [3]").
        mm = re.match(r"(\d{4})-(\d{2})-(\d{2})", c[i_add])
        if mm:
            added = datetime(int(mm[1]), int(mm[2]), int(mm[3]), tzinfo=UTC)
        out.append((c[i_sym].upper(), added))
    return out


def fetch_index(index: str) -> tuple[str, list[tuple[str, datetime | None]]]:
    """Return (mic, [(symbol, join_date)]) for a supported index."""
    key = index.upper().replace("&", "").replace(" ", "").replace("-", "")
    if key not in SUPPORTED:
        raise ValueError(
            f"Index {index!r} is not built in (supported: {', '.join(SUPPORTED)}). "
            "For other markets, import a membership history CSV with `learntrade universe import`."
        )
    if key in _NSE_FILES:
        r = httpx.get(_NSE_URL.format(file=_NSE_FILES[key]), timeout=30, follow_redirects=True,
                      headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                                             "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0"})
        r.raise_for_status()
        return SUPPORTED[key][0], parse_nse_index_csv(r.text)
    r = httpx.get(_SP500_URL, headers={"User-Agent": "LearnTrade/0.1 (research)"},
                  timeout=30, follow_redirects=True)
    r.raise_for_status()
    return SUPPORTED[key][0], parse_sp500_table(r.text)
