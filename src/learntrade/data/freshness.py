"""
How old prices are.

A value worked out from last week's prices is last week's value. Everything that shows a price or
a value says which day its prices are from, and says so louder when newer ones should exist.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from learntrade.data.store import PITStore

STALE_AFTER = 2          # weekdays of missing closes; one alone is often just a market holiday
STRAGGLER_AFTER = 3      # weekdays behind the other prices


def weekdays_behind(last: date, today: date) -> int:
    """Weekdays after ``last`` and before ``today``: closes that should be known but are not.
    Today is not counted, because its close may not be out yet."""
    between = range(1, max(0, (today - last).days))
    return sum((last + timedelta(days=i)).weekday() < 5 for i in between)


def day_text(day: date) -> str:
    return f"{day.day} {day:%b %Y}"


def price_dates(newest: Mapping[str, date], today: date) -> dict[str, Any] | None:
    """
    The day a group of prices is from, given each one's newest price day.

    The day is the middle one, so a few fresh prices cannot make an old group look new (nor one
    suspended share make a fresh group look old). ``older`` names those well behind the rest.
    """
    if not newest:
        return None
    days = sorted(newest.values())
    day = days[(len(days) - 1) // 2]
    age, stale = (today - day).days, weekdays_behind(day, today) >= STALE_AFTER
    text = f"Prices are from {day_text(day)}"
    return {
        "date": day.isoformat(), "days_old": age, "stale": stale,
        "text": f"{text}, {age} days ago. Newer ones have not been downloaded." if stale else f"{text}.",
        "older": [{"name": n, "date": d.isoformat()} for n, d in sorted(newest.items())
                  if weekdays_behind(d, day) >= STRAGGLER_AFTER],
    }


def stamp(newest: Mapping[str, date]) -> str:
    """Changes whenever any member of the group gets a newer price, or the group itself changes."""
    rows = json.dumps(sorted((k, d.isoformat()) for k, d in newest.items()))
    return hashlib.sha256(rows.encode()).hexdigest()[:16]


def list_dates(store: PITStore, mic: str) -> dict[str, Any] | None:
    """The day a market's stock list is priced on. Prices fetched for the portfolio or for a single
    stock do not count: they say nothing about how old the rest of the list is."""
    now = datetime.now(tz=UTC)
    newest = store.newest_bars(store.get_universe(mic, now))
    if not newest and (last := store.last_bar_time(mic)):       # prices without a list
        newest = {mic: last.date()}
    return price_dates(newest, now.date())
