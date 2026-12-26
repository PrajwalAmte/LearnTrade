"""How far ahead the models look. Every other part of LearnTrade takes the list from here."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Horizon:
    id: str
    forward_days: int       # trading days ahead
    label: str              # as shown to the user


HORIZONS: dict[str, Horizon] = {h.id: h for h in (
    Horizon("swing_5d", 5, "about 1 week"),
    Horizon("swing_20d", 20, "about 1 month"),
    Horizon("positional_60d", 60, "about 3 months"),
)}


def get_horizon(horizon_id: str) -> Horizon:
    if horizon_id not in HORIZONS:
        raise ValueError(f"Unknown horizon {horizon_id!r}. Use one of: "
                         + ", ".join(f"{h.id} ({h.label})" for h in HORIZONS.values()) + ".")
    return HORIZONS[horizon_id]
