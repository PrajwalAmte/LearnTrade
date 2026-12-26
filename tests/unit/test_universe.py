"""Stock lists: typing one, importing one, and using past members only for the days they were members."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from learntrade.data.index_history import parse_nse_index_csv, parse_sp500_table
from learntrade.data.store import PITStore
from learntrade.data.universe import (
    import_csv,
    membership_filter,
    save_list,
    save_snapshots,
    snapshots_from_added_dates,
)


def day(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, tzinfo=UTC)


NOW = datetime.now(tz=UTC)


@pytest.fixture
def store(tmp_path):
    with PITStore(tmp_path / "data") as s:
        yield s


def listed(store: PITStore, mic: str, at: datetime = NOW) -> list[str]:
    return [str(i) for i in store.get_universe(mic, at + timedelta(minutes=1))]


# ── A plain list ─────────────────────────────────────────────────────────────

def test_each_market_has_its_own_list(store):
    save_list(store, "XNYS", ["ibm", "AAPL"], NOW)
    save_list(store, "XNSE", ["INFY"], NOW)
    assert listed(store, "XNYS") == ["XNYS:IBM", "XNYS:AAPL"] and listed(store, "XNSE") == ["XNSE:INFY"]


def test_a_list_does_not_exist_before_it_was_saved(store):
    save_list(store, "XNYS", ["IBM"], day(2024, 1, 1))
    assert listed(store, "XNYS", day(2020, 1, 1)) == []


def test_a_new_list_replaces_the_old_one(store):
    """Two lists typed at different times are not a history of who was in an index."""
    save_list(store, "XNSE", ["A", "B", "C"], NOW - timedelta(days=10))
    save_list(store, "XNSE", ["C", "D", "E"], NOW - timedelta(days=1))
    history = store.get_model_history("XNSE", NOW)
    assert [members for _, members in history] == [["C", "D", "E"]]
    assert listed(store, "XNSE") == ["XNSE:C", "XNSE:D", "XNSE:E"]
    assert {str(i) for i in store.get_universe_union("XNSE", NOW)} == {"XNSE:C", "XNSE:D", "XNSE:E"}
    old = pl.DataFrame({"event_time": [NOW - timedelta(days=300)] * 3,
                        "instrument_id": ["XNSE:C", "XNSE:D", "XNSE:E"]})
    kept, info = membership_filter(old, history)
    assert info["mode"] == "current_list" and kept.height == 3


def test_import_csv(store, tmp_path):
    file = tmp_path / "list.csv"
    file.write_text("symbol\nGOOG\namzn\n\n")
    assert import_csv(store, "XNAS", file) == 1
    assert listed(store, "XNAS") == ["XNAS:GOOG", "XNAS:AMZN"]
    with pytest.raises(ValueError, match="no column called 'ticker'.*symbol"):
        import_csv(store, "XNAS", file, "ticker")


# ── A history of members ─────────────────────────────────────────────────────

def test_an_index_import_keeps_its_history_until_a_list_is_typed(store):
    save_snapshots(store, "XNYS", [(NOW - timedelta(days=400), ["A", "B"]),
                                   (NOW - timedelta(days=100), ["A", "B", "C"])], "index:SP500")
    assert len(store.get_model_history("XNYS", NOW)) == 2
    save_list(store, "XNYS", ["X", "Y"], NOW)
    assert [members for _, members in store.get_model_history("XNYS", NOW)] == [["X", "Y"]]


def test_downloading_an_index_again_keeps_every_member(store):
    """Most of its dates are the same as last time. They used to be skipped as already stored."""
    later = [(day(2023, 1, 1), ["A", "B"]), (day(2024, 1, 1), ["A", "B", "C"])]
    save_snapshots(store, "XNYS", [(day(2021, 1, 1), ["A"]), *later], "index:SP500", for_model=True)
    save_snapshots(store, "XNYS", [(day(2021, 2, 1), ["A"]), *later], "index:SP500", for_model=True)
    assert [members for _, members in store.get_model_history("XNYS", NOW)] == [
        ["A"], ["A", "B"], ["A", "B", "C"]]


def test_join_dates_become_a_history_starting_at_the_first_day_needed():
    added = {"OLD": day(1999, 1, 1), "OLD2": day(2005, 5, 5), "NEW": day(2024, 6, 1), "UNKNOWN": None}
    assert snapshots_from_added_dates(added, collapse_before=day(2023, 1, 1)) == [
        (day(2023, 1, 1), ["OLD", "OLD2", "UNKNOWN"]), (day(2024, 6, 1), ["NEW", "OLD", "OLD2", "UNKNOWN"])]


def test_a_file_with_join_dates(store, tmp_path):
    file = tmp_path / "members.csv"
    file.write_text("symbol,date_added\nAAA,1990-01-01\nBBB,2024-06-01\n")
    assert import_csv(store, "XNYS", file, added_column="date_added", collapse_before=day(2023, 1, 1)) == 2
    assert {str(i) for i in store.get_universe_union("XNYS", day(2025, 1, 1))} == {"XNYS:AAA", "XNYS:BBB"}
    assert listed(store, "XNYS", day(2024, 1, 1)) == ["XNYS:AAA"]            # BBB had not joined yet


def _ten_days() -> pl.DataFrame:
    days = [day(2024, 1, 1) + timedelta(days=i) for i in range(10)]
    return pl.DataFrame({"event_time": days * 2, "instrument_id": ["XNYS:AAA"] * 10 + ["XNYS:BBB"] * 10})


@pytest.mark.parametrize("history, days_of_bbb", [
    ([(day(2024, 1, 1), ["AAA", "BBB"]), (day(2024, 1, 5), ["AAA"])], range(1, 5)),      # leaves on the 5th
    ([(day(2024, 1, 1), ["AAA"]), (day(2024, 1, 6), ["AAA", "BBB"])], range(6, 11)),     # joins on the 6th
])
def test_a_stock_is_used_only_on_days_it_was_a_member(history, days_of_bbb):
    rows, info = membership_filter(_ten_days(), history)
    assert info["mode"] == "point_in_time"
    assert rows.filter(pl.col("instrument_id") == "XNYS:AAA").height == 10
    bbb = rows.filter(pl.col("instrument_id") == "XNYS:BBB")["event_time"]
    assert [d.day for d in bbb] == list(days_of_bbb)


def test_training_uses_each_stock_only_while_it_was_a_member(tmp_path, monkeypatch):
    from learntrade.quant.trainer import QuantTrainer
    from learntrade.setup.demo import generate_demo_data

    with PITStore(tmp_path) as store:
        generate_demo_data(store, mic="XNYS", n_days=420, seed=3)
        joined, everyone = NOW - timedelta(days=200), [f"SYM{i:02d}" for i in range(50)]
        history = [(NOW - timedelta(days=900), everyone[1:]), (joined, everyone)]
        monkeypatch.setattr(store, "get_model_history", lambda mic, as_of: history)
        data = QuantTrainer(store, "swing_20d").build_dataset(
            "XNYS", NOW - timedelta(days=700), datetime.now(tz=UTC))
    first = {s: data.rows.filter(pl.col("instrument_id") == f"XNYS:{s}")["event_time"].min()
             for s in ("SYM00", "SYM01")}
    assert first["SYM00"] >= joined - timedelta(days=1) and first["SYM01"] < joined - timedelta(days=100)
    assert data.membership["mode"] == "point_in_time"


def test_parse_sp500_table():
    page = '''<table class="wikitable" id="constituents"><tbody>
    <tr><th>Symbol</th><th>Security</th><th>Date added</th></tr>
    <tr><td><a>MMM</a></td><td>3M</td><td>1957-03-04</td></tr>
    <tr><td>BRK.B</td><td>Berkshire</td><td>2010-02-16 [3]</td></tr>
    <tr><td>XYZ</td><td>NoDate</td><td></td></tr>
    </tbody></table><table id="other"></table>'''
    assert parse_sp500_table(page)[:3] == [
        ("MMM", day(1957, 3, 4)), ("BRK.B", day(2010, 2, 16)), ("XYZ", None)]


def test_parse_nse_index_csv():
    text = "\ufeffCompany Name,Industry,Symbol,Series,ISIN Code\nABB India Ltd.,Capital Goods,ABB,EQ,INE117A01022\n"
    assert parse_nse_index_csv(text) == [("ABB", None)]
    with pytest.raises(ValueError, match="no Symbol column"):
        parse_nse_index_csv("a,b\n1,2\n")
