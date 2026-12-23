"""
The user's own rules for the portfolio, and the tax rates used for estimates.

Read from ``<data>/portfolio/policy.toml`` (see ``config/portfolio_policy.example.toml``). Every
value has a default, so the file only needs what differs. The limit defaults are starting points,
not recommendations; the tax rates are for Indian capital gains as of FY 2026-27 and should be
checked against the current law.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover  (python < 3.11)
    import tomli as tomllib

logger = logging.getLogger(__name__)


@dataclass
class Policy:
    # Limits (fractions of the portfolio; sector and size are of directly held stocks)
    max_stock: float = 0.15
    max_sector: float = 0.30
    max_small_mid: float = 0.50
    # Target mix by asset class, e.g. {"Indian stocks": 0.4, "Equity funds": 0.4, "Gold": 0.1}
    targets: dict[str, float] = field(default_factory=dict)
    band: float = 0.05                 # how far from a target before it is flagged
    # Stops
    max_loss_from_cost: float = 0.25
    max_fall_from_high: float = 0.30
    stale_after_days: int = 3
    # Tax
    equity_stcg: float = 0.20
    equity_ltcg: float = 0.125
    ltcg_exemption: float = 125_000.0
    other_ltcg: float = 0.125
    slab_rate: float = 0.30            # your income-tax slab, for gains taxed at slab
    cess: float = 0.04
    bonuses: list[tuple[str, date]] = field(default_factory=list)   # (instrument id, date)

    source: str = "built-in defaults"

    @property
    def set_by_user(self) -> bool:
        """False while there is no policy.toml, so nothing calls the built-in limits "yours"."""
        return self.source != "built-in defaults"
    problems: list[str] = field(default_factory=list)


_SECTIONS = {
    "limits": ("max_stock", "max_sector", "max_small_mid"),
    "stops": ("max_loss_from_cost", "max_fall_from_high", "stale_after_days"),
    "tax": ("equity_stcg", "equity_ltcg", "ltcg_exemption", "other_ltcg", "slab_rate", "cess"),
}


def policy_path(data_dir: Path) -> Path:
    return Path(data_dir) / "portfolio" / "policy.toml"


def load_policy(data_dir: Path) -> Policy:
    """The user's policy. A broken file is reported in ``problems``, not silently ignored."""
    p = policy_path(data_dir)
    out = Policy()
    if not p.exists():
        return out
    try:
        raw: dict[str, Any] = tomllib.loads(p.read_text())
    except (tomllib.TOMLDecodeError, OSError) as exc:
        out.problems.append(f"{p.name} could not be read ({exc}); built-in defaults are used.")
        return out
    out.source = str(p)
    for section, keys in _SECTIONS.items():
        values = raw.get(section) or {}
        for key, value in values.items():
            if key == "bonus":
                continue
            if key not in keys or not isinstance(value, (int, float)):
                out.problems.append(f"{p.name}: [{section}] {key} is not a setting; ignored.")
                continue
            setattr(out, key, value)
    targets = dict(raw.get("targets") or {})
    out.band = float(targets.pop("band", out.band))
    out.targets = {k: float(v) for k, v in targets.items() if isinstance(v, (int, float))}
    if out.targets and abs(sum(out.targets.values()) - 1) > 0.02:
        out.problems.append(f"{p.name}: [targets] add up to {sum(out.targets.values()):.0%}, "
                            "not 100%.")
    for b in (raw.get("tax") or {}).get("bonus") or []:
        try:
            sym = str(b["symbol"]).upper()
            day = b["date"] if isinstance(b["date"], date) else date.fromisoformat(str(b["date"]))
            out.bonuses.append((sym if ":" in sym else f"XNSE:{sym}", day))
        except (KeyError, ValueError, TypeError):
            out.problems.append(f"{p.name}: a [[tax.bonus]] entry needs symbol and date; ignored.")
    return out
