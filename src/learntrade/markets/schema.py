"""What a market file (``markets/<code>.yaml``) says about one stock exchange."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")       # a misspelt setting is an error, not ignored


class Commission(_Strict):
    """What a broker charges per trade. "bps" are hundredths of a percent of the trade's value."""

    type: Literal["zero", "flat", "bps", "flat_or_bps"] = "bps"
    flat: float = Field(0.0, ge=0)
    bps: float = Field(0.0, ge=0)
    take: Literal["min", "max"] = "max"             # for flat_or_bps: the smaller or larger of the two


class Tax(_Strict):
    name: str
    side: Literal["buy", "sell", "both"]
    bps: float = Field(ge=0)


class Costs(_Strict):
    commission: Commission
    taxes: list[Tax] = []
    exchange_fee_bps: float = Field(0.0, ge=0)
    regulatory_fee_bps: float = Field(0.0, ge=0)
    vat_percent: float = Field(0.0, ge=0)           # GST/VAT on the commission and exchange fee
    impact: float = Field(0.1, ge=0)                # how much a large order moves its own price


class MarketPack(_Strict):
    mic: str                                        # the exchange's official four-letter code
    name: str
    country: str = ""
    currency: str = Field(min_length=3, max_length=3)
    calendar: str                                   # a calendar name from exchange_calendars
    benchmark: str | None = None                    # the index stocks are compared with
    costs: Costs
