"""
The types every part of LearnTrade shares: instrument ids, stored data points and forecasts.
Times are always UTC.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, GetCoreSchemaHandler
from pydantic_core import CoreSchema, core_schema


class InstrumentId(str):
    """
    '<MIC>:<SYMBOL>'  e.g. 'XNYS:IBM', 'XNSE:RELIANCE', 'XTKS:7203'.

    Always upper-cased.
    """

    __slots__ = ()

    def __new__(cls, value: str) -> InstrumentId:
        value = value.upper().strip()
        if ":" not in value:
            raise ValueError(f"InstrumentId must be '<MIC>:<SYMBOL>', got {value!r}")
        return str.__new__(cls, value)

    @property
    def mic(self) -> str:
        return self.split(":")[0]

    @property
    def symbol(self) -> str:
        return self.split(":")[1]

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        return core_schema.no_info_plain_validator_function(
            cls._validate,
            serialization=core_schema.plain_serializer_function_ser_schema(str),
        )

    @classmethod
    def _validate(cls, value: Any) -> InstrumentId:
        if isinstance(value, cls):
            return value
        return cls(str(value))


class Observation(BaseModel):
    """
    One data point from a source.

    ``event_time``   is when it happened, or the period it refers to.
    ``available_at`` is when it became public. Queries filter on this one, so nothing is ever used
    before it could have been known.
    """

    instrument_id: InstrumentId | None = None   # None for a whole market, e.g. a stock list
    source_id: str
    kind: Literal["bar", "fundamental", "news", "corporate_action", "universe", "other"]
    event_time: datetime
    available_at: datetime
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    payload: dict[str, Any]
    source_version: str = "1"


class ForecastQuantiles(BaseModel):
    q05: float
    q25: float
    q50: float
    q75: float
    q95: float


class Forecast(BaseModel):
    """
    What a model says about one instrument over one horizon. ``expected_return`` is relative to
    the market's benchmark.
    """

    instrument_id: InstrumentId
    as_of: datetime
    horizon: str                    # e.g. "swing_20d"
    expected_return: float
    p_positive: float               # chance of beating the benchmark
    volatility: float               # annualised
    quantiles: ForecastQuantiles
    model_id: str
