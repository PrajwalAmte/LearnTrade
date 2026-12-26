"""Finding and reading the market files. The folder is ``markets/`` at the top of the project."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from learntrade.markets.schema import MarketPack

MARKETS_DIR = next((p / "markets" for p in Path(__file__).resolve().parents
                    if (p / "markets" / "generic.yaml").exists()), Path("markets"))


@lru_cache(maxsize=64)
def get_pack(mic: str) -> MarketPack:
    """The settings of one exchange; an exchange without its own file gets ``generic.yaml``."""
    mic = mic.upper()
    own = MARKETS_DIR / f"{mic}.yaml"
    path = own if own.exists() else MARKETS_DIR / "generic.yaml"
    if not path.exists():
        raise FileNotFoundError(f"No market file for {mic} in {MARKETS_DIR}.")
    return MarketPack.model_validate({**yaml.safe_load(path.read_text(encoding="utf-8")), "mic": mic})


def list_packs() -> list[str]:
    """The codes of all exchanges with a file."""
    return sorted(p.stem for p in MARKETS_DIR.glob("*.yaml") if p.stem != "generic")


def check_pack(mic: str) -> str | None:
    """What is wrong with an exchange's file, or None."""
    import exchange_calendars

    try:
        exchange_calendars.get_calendar(get_pack(mic).calendar)
    except Exception as exc:
        return str(exc)
    return None
