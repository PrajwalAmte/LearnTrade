"""The commands, run one after the other on the demo, the way someone would use them."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from learntrade.cli.main import app
from learntrade.core import config


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Runs a command in a folder with demo data and one trained model."""
    folder = tmp_path_factory.mktemp("commands")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(folder)
        patch.setenv("LEARNTRADE_DATA_DIR", str(folder / "data"))
        patch.setenv("COLUMNS", "200")
        patch.delenv("LEARNTRADE_CONFIG_FILE", raising=False)
        patch.setattr(config, "_config", None)
        patch.setattr("learntrade.stocks.fetch_consensus", lambda *a, **k: None)

        def command(line: str, code: int = 0) -> str:
            result = CliRunner().invoke(app, line.split())
            assert result.exit_code == code, result.output
            return " ".join(result.output.split())

        command("demo --days 600")
        assert "Verdict:" in command("train --since 2020-01-01")
        yield command


@pytest.mark.parametrize("line, says", [
    ("doctor", "XNYS: 50 stocks in your list."),
    ("rank --top 3", "Top 3 of 48, XNYS"),
    ("analyze XNYS:SYM12", "Recent news"),
    ("data check --since 2025-06-01", "data points stored"),
    ("news show XNYS:SYM12 --days 90", "•"),
    ("universe list --mic XNYS", "SYM12"),
    ("market list", "XNSE"),
    ("market validate", "XNSE"),
    ("portfolio show", "Sample Gold ETF"),
    ("portfolio tax", ""),
    ("portfolio check", ""),
    ("portfolio rebalance", ""),
    ("portfolio room", ""),
    ("portfolio waiting", ""),
    ("portfolio before-buying SYM12 1000", ""),
    ("portfolio before-selling SYM12", ""),
    ("portfolio why SYM12", ""),
    ("portfolio because SYM12 It_grows --watch-for the_founder_leaves", ""),
    ("portfolio reasons", "It_grows"),
    ("portfolio decide SYM12 hold It_still_grows", ""),
    ("portfolio review", ""),
    ("portfolio ghost", ""),
])
def test_command(run, line, says):
    assert says in run(line)


def test_evaluate_saves_a_report(run):
    assert "Saved to research/reports/" in run("evaluate --since 2020-01-01 --holdout-days 60")


def test_a_mistake_is_one_plain_line_and_a_failure(run):
    assert "ridge, lgbm, lgbm_rank" in run("train --model magic", code=1)
    assert "No trade history yet" in run("portfolio performance", code=1)
    assert "YYYY-MM-DD" in run("train --since yesterday", code=1)
    assert "Traceback" not in run("rank --horizon swing_60d", code=1)
    assert "No stock list for XLON" in run("train --market XLON", code=1)      # so that a setup stops here
