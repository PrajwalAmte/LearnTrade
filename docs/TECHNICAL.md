# How LearnTrade works

For anyone changing the code. [STATUS.md](STATUS.md) says what has been tested.

## Run it from source

```bash
uv sync --extra dev
```

```bash
uv run learntrade serve --open
```

```bash
uv run pytest
```

```bash
uv run ruff check .
```

`LEARNTRADE_DATA_DIR=/some/folder` points any command at another data folder, so you can try things (`learntrade demo`) without touching your own. For Docker, use `docker compose up`.

## The shape of it

```mermaid
flowchart LR
    S[Free sources<br/>Yahoo, SEC, NSE, AMFI, news] --> D[(data/)]
    B[Broker file or Kite sync] --> D
    D --> P[portfolio/<br/>what you own]
    D --> Q[quant/<br/>zones, profile, models]
    P --> W[Web page]
    Q --> W
    P --> C[Terminal]
    Q --> C
    P --> M[MCP server]
    Q --> M
    M --> A[Ask]
```

The web page, the terminal and the MCP server are thin: all three call the same functions, so they give the same answers. Ask runs your Claude Code or Codex with only `learntrade mcp --ask-only` to look things up in.

| Folder (`src/learntrade/`) | What is in it |
|---|---|
| `portfolio/` | Everything about what you own. `state.py` loads it once; the other files each answer one question |
| `stocks.py` | The Stocks page: the ranked list, and everything known about one stock |
| `quant/` | Zones, market profile, models, and the rules for what may be shown (`trust.py`) |
| `features/` | The numbers a model sees about a stock on a day |
| `backtest/` | The tests behind `evaluate` and `sweep` |
| `data/` | Downloading and storing. `data/providers/` has one file per source |
| `markets/` | Reading the market files, and what a trade costs |
| `api/` | The web server. The page itself is one file, `api/static/index.html`, with no build step |
| `cli/` | The terminal commands |
| `mcp_server.py`, `ask.py` | The tools for AI assistants, and the Ask page |
| `setup/` | The demo data and `doctor` |
| `core/` | Shared types, settings and error messages |

## Where things are stored

All in `data/`, which git ignores.

| File | What it holds |
|---|---|
| `learntrade.duckdb` | Prices, company results, splits, dividends and stock lists |
| `corpus.duckdb` | Headlines |
| `models/` | Each trained model, its probabilities and its test report |
| `portfolio/holdings.json` | What you own now. `portfolio/` also keeps a dated copy of every import |
| `portfolio/trades.json` | Every buy and sell |
| `portfolio/theses.json`, `decisions.json` | Your reasons and your decision journal |
| `portfolio/policy.toml` | Your limits and tax rates |

Other small `.json` files in `data/` are caches and are rebuilt when needed.

## Rules the code keeps

1. **Nothing from the future.** Every stored fact has the time it became known (`available_at`), and every query takes an `as_of`. A company result counts from its filing date, or 60 to 90 days after the period when that date is not known. `tests/unit/test_no_early_prices.py` checks this.
2. **Forecasts and calls have to be earned.** `quant/reliability.py` grades a model on days it never saw, and `quant/trust.py` decides what may be shown. A Buy, Add, Trim or Sell needs a rule that passed in `quant/zone_backtest.py`. Funds and indices never get a score.
3. **Nothing trades.** There is no code that can place an order.
4. **Your data stays here.** Only symbols, fund codes and company names go to data sources. The exceptions are Ask and AI tools the user connects.

## How a model is trained and tested

1. For each stock and past day, take its indicators and what it then returned compared with the market index.
2. Set the most recent 120 trading days aside.
3. Walk forward through the rest: learn from earlier days, score later ones, leaving a gap so that no return overlaps both.
4. Learn how often each score came true, to turn scores into probabilities.
5. Score the 120 days once, write the report, then fit on everything and save.

In India and the USA the model learns from the Nifty 500 or S&P 500, not only from the user's own list. Where a membership history is stored, a stock counts only on days it was in the index.

## Add a market

```bash
uv run learntrade market new --mic XJSE
```

This writes `markets/XJSE.yaml`. Fill in the currency, benchmark, trading calendar (a name from `exchange_calendars`) and costs; `markets/XNSE.yaml` is a full example. Then check it:

```bash
uv run learntrade market validate
```

To get prices from Yahoo, add the exchange's symbol ending to `data/providers/yahoo.py`.

## Add a data source

Write a class with `id`, `capabilities`, `markets` and `fetch(request)` (see `data/providers/base.py`), give it a name in `data/providers/registry.py`, and list that name under `[data.providers]` in `config/learntrade.toml`. `fetch` returns observations with the time each one became known.

## Settings

| File | For |
|---|---|
| `config/learntrade.toml` | Data folder, default market, sources. Copy `learntrade.example.toml` |
| `data/portfolio/policy.toml` | Limits, targets, stops and tax rates. Copy `portfolio_policy.example.toml` |
| `.env` | Your contact line for the SEC. Copy `.env.example` |

All three are optional.
