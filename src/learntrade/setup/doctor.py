"""``learntrade doctor``: finds common setup problems and says how to fix each one."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from learntrade.core.config import AppConfig, AppSecrets, load_config
from learntrade.data.store import PITStore


@dataclass(frozen=True)
class Finding:
    level: Literal["error", "warning", "ok"]
    message: str
    fix: str | None = None


def run_doctor() -> list[Finding]:
    """What was found, most serious first."""
    try:
        cfg = load_config()
    except ValueError as exc:
        return [Finding("error", f"The settings file cannot be read: {exc}",
                        "Correct it, or delete it to use the defaults.")]
    findings = _data(cfg)
    if "XNYS" in cfg.markets_enabled and "sec_edgar" in cfg.data.providers.fundamentals \
            and not AppSecrets().sec_user_agent:
        findings.append(Finding(
            "warning", "Financials of US companies come from the SEC, which asks who is downloading.",
            'Add LEARNTRADE_SEC_USER_AGENT="Your Name you@example.com" to the .env file.'))
    return sorted(findings, key=lambda f: ("error", "warning", "ok").index(f.level))


def _data(cfg: AppConfig) -> list[Finding]:
    folder = cfg.workspace.data_dir
    if not (folder / "learntrade.duckdb").exists():
        return [Finding("error", f"There is no data in {folder.resolve()} yet.",
                        "Run `learntrade serve --open` and choose your stocks, or `learntrade demo` to try "
                        "it with made-up data.")]
    try:
        store = PITStore(folder, lock_wait=2)
    except Exception as exc:
        return [Finding("error", f"The data file cannot be opened: {str(exc).splitlines()[0]}",
                        "Close other LearnTrade windows and AI tools that use it, then try again.")]
    findings, now = [], datetime.now(tz=UTC)
    with store:
        findings.append(Finding("ok", f"{store.count():,} data points in {folder.resolve()}."))
        for mic in cfg.markets_enabled:
            n = len(store.get_universe(mic, now))
            findings.append(
                Finding("ok", f"{mic}: {n} stocks in your list.") if n else
                Finding("warning", f"{mic} is enabled but has no stock list, so it cannot be ranked.",
                        f"Run `learntrade universe import stocks.csv --mic {mic}` (a CSV file with a "
                        "'symbol' column)."))
    return findings
