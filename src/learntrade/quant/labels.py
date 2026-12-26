"""What the models learn to predict: a stock's later return, minus the market index's."""

from __future__ import annotations

import polars as pl


def forward_returns(bars: pl.DataFrame, forward_days: int,
                    benchmark: pl.DataFrame | None = None) -> pl.DataFrame:
    """
    [instrument_id, event_time, label, label_available_at]: the log return over the next
    ``forward_days`` bars, less the benchmark's over the same days when ``benchmark`` (from
    ``benchmark_returns``) is given.

    ``label_available_at`` is the day the return became known. Rows whose window has not finished
    yet are left out.
    """
    if forward_days <= 0:
        raise ValueError(f"forward_days must be positive, got {forward_days}")
    prices, close = _prices(bars, ["instrument_id", "event_time"])
    labels = prices.select(
        "instrument_id", "event_time",
        (close.shift(-forward_days).over("instrument_id") / close).log().alias("label"),
        pl.col("event_time").shift(-forward_days).over("instrument_id").alias("label_available_at"))
    if benchmark is not None:
        labels = labels.join(benchmark, on="event_time", how="left").with_columns(
            pl.col("label") - pl.col("benchmark_return")).drop("benchmark_return")
    return labels.drop_nulls()


def benchmark_returns(bars: pl.DataFrame, forward_days: int) -> pl.DataFrame:
    """[event_time, benchmark_return] from the index's own prices."""
    if bars.is_empty():
        return pl.DataFrame()
    prices, close = _prices(bars, ["event_time"])
    return prices.select(
        "event_time", (close.shift(-forward_days) / close).log().alias("benchmark_return")).drop_nulls()


def _prices(bars: pl.DataFrame, order: list[str]) -> tuple[pl.DataFrame, pl.Expr]:
    """Sorted bars and the split- and dividend-adjusted close when there is one."""
    column = "adj_close" if "adj_close" in bars.columns else "close"
    return (bars.sort(order).with_columns(pl.col(column).cast(pl.Float64, strict=False)),
            pl.col(column))
