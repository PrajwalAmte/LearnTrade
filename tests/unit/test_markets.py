"""The market files that come with LearnTrade, and the checks on your own."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from learntrade.markets.loader import check_pack, get_pack, list_packs
from learntrade.markets.schema import MarketPack


def test_the_main_markets_are_there():
    assert {"XNYS", "XNAS", "XNSE", "XBOM"} <= set(list_packs())


@pytest.mark.parametrize("mic", [*list_packs(), "XXXX"])        # XXXX has no file: generic.yaml
def test_every_market_file_is_usable(mic: str):
    assert check_pack(mic) is None
    pack = get_pack(mic)
    assert pack.mic == mic and pack.currency.isupper()


def test_a_misspelt_setting_is_an_error():
    good = get_pack("XNYS").model_dump()
    with pytest.raises(ValidationError, match="curency"):
        MarketPack.model_validate({**good, "curency": "USD"})
    with pytest.raises(ValidationError, match="vat_percent"):
        MarketPack.model_validate({**good, "costs": {**good["costs"], "vat_percent": -1}})


def test_an_unknown_calendar_is_reported(monkeypatch):
    from learntrade.markets import loader
    broken = get_pack("XNYS").model_copy(update={"calendar": "NOWHERE"})
    monkeypatch.setattr(loader, "get_pack", lambda mic: broken)
    assert "NOWHERE" in str(check_pack("XNYS"))
