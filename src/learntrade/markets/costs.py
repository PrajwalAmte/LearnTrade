"""What one trade costs: commission, taxes, fees, the bid-ask spread and moving the price."""

from __future__ import annotations

import math
from dataclasses import astuple, dataclass
from typing import Literal

from learntrade.markets.schema import Commission, MarketPack


@dataclass(frozen=True)
class TradeCost:
    """Amounts in the stock's own currency."""

    commission: float = 0.0
    taxes: float = 0.0
    fees: float = 0.0
    vat: float = 0.0
    spread: float = 0.0
    impact: float = 0.0

    @property
    def total(self) -> float:
        return sum(astuple(self))


def commission(c: Commission, amount: float) -> float:
    share = amount * c.bps / 10_000
    if c.type == "flat_or_bps":
        return min(c.flat, share) if c.take == "min" else max(c.flat, share)
    return {"zero": 0.0, "flat": c.flat, "bps": share}[c.type]


def compute_trade_cost(side: Literal["buy", "sell"], quantity: float, price: float, pack: MarketPack,
                       volatility: float = 0.0, daily_volume: float = 0.0) -> TradeCost:
    """
    The cost of buying or selling shares that are kept at least overnight.

    Spread and price impact are only estimated when the stock's yearly ``volatility`` (0.2 = 20%) is
    given; impact also needs its ``daily_volume`` in shares.
    """
    amount = quantity * price
    if amount <= 0:
        return TradeCost()
    c = pack.costs
    brokerage = commission(c.commission, amount)
    exchange_fee = amount * c.exchange_fee_bps / 10_000
    daily_swing = volatility / math.sqrt(252)
    return TradeCost(
        commission=brokerage,
        taxes=sum(amount * t.bps / 10_000 for t in c.taxes if t.side in (side, "both")),
        fees=exchange_fee + amount * c.regulatory_fee_bps / 10_000,
        vat=(brokerage + exchange_fee) * c.vat_percent / 100,
        spread=amount * daily_swing * 0.005,        # half the gap between buyers' and sellers' prices
        impact=(amount * c.impact * daily_swing * math.sqrt(quantity / daily_volume)
                if daily_volume > 0 else 0.0))
