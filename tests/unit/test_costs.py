"""What a trade costs, by the rules in each market file."""

from __future__ import annotations

import pytest

from learntrade.markets.costs import commission, compute_trade_cost
from learntrade.markets.loader import get_pack
from learntrade.markets.schema import Commission


@pytest.mark.parametrize("rule, amount, expected", [
    (Commission(type="zero"), 10_000, 0),
    (Commission(type="flat", flat=5), 10_000, 5),
    (Commission(type="bps", bps=10), 10_000, 10),
    (Commission(type="flat_or_bps", flat=5, bps=10, take="min"), 1_000_000, 5),
    (Commission(type="flat_or_bps", flat=5, bps=10, take="min"), 10, 0.01),
    (Commission(type="flat_or_bps", flat=5, bps=10, take="max"), 10, 5),
])
def test_commission(rule: Commission, amount: float, expected: float):
    assert commission(rule, amount) == pytest.approx(expected)


def test_new_york_taxes_only_sales():
    pack = get_pack("XNYS")
    buy, sell = (compute_trade_cost(side, 100, 50, pack) for side in ("buy", "sell"))
    assert buy.commission == buy.taxes == 0             # retail brokers charge no commission
    assert buy.fees > 0 and sell.taxes > 0
    assert sell.total == pytest.approx(sell.taxes + sell.fees)


def test_india_charges_securities_tax_and_gst():
    cost = compute_trade_cost("buy", 10, 1000, get_pack("XNSE"))
    assert cost.taxes >= 10                 # securities transaction tax alone is 0.1%
    assert cost.vat > 0


def test_a_large_order_moves_the_price():
    pack = get_pack("XNYS")
    small, large = (compute_trade_cost("buy", n, 50, pack, volatility=0.2, daily_volume=1_000_000)
                    for n in (100, 100_000))
    assert large.impact / 100_000 > small.impact / 100          # also per share
    assert small.spread / 100 == pytest.approx(large.spread / 100_000)


def test_nothing_traded_costs_nothing():
    assert compute_trade_cost("buy", 0, 50, get_pack("XNSE"), 0.2, 1_000_000).total == 0
