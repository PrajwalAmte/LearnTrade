"""The types every part shares."""

from __future__ import annotations

import pytest

from learntrade.core.types import InstrumentId


def test_an_instrument_id_is_a_market_and_a_symbol():
    iid = InstrumentId(" xnys:ibm ")
    assert iid == "XNYS:IBM"
    assert (iid.mic, iid.symbol) == ("XNYS", "IBM")


def test_an_instrument_id_without_a_market_is_refused():
    with pytest.raises(ValueError, match="<MIC>:<SYMBOL>"):
        InstrumentId("XNYSIIBM")
