# LearnTrade

**See what you own, what it really earned, and what a buy or sell would do, before you do it.**

LearnTrade is a free, open-source portfolio tool that runs on your own computer. It works best for Indian investors (Zerodha, Groww), and can follow stocks in India, the USA, the UK, Germany, Japan and Australia.

It never trades, needs no account, and gives information, not financial advice.

| Page | What it is for |
|---|---|
| [**My portfolio**](#my-portfolio) | What you own, what needs attention, your real returns and tax |
| [**Ask**](#ask) | Questions in plain words: "Can I sell this?", "Why is it falling?", "What can I add?" |
| [**Stocks**](#stocks) | Where any stock stands against its market, with price zones to watch |

---

## Install

You need Windows, Mac or Linux, about 2 GB of free space, and the internet the first time.

1. **Download.** On GitHub, click the green **Code** button, then **Download ZIP**, and unzip it anywhere.
2. **Double-click the starter for your computer.** The first start takes a few minutes; later ones a few seconds.

   | Your computer | File | If it is blocked |
   |---|---|---|
   | Windows | `Start LearnTrade.bat` | Click **More info**, then **Run anyway** |
   | Mac | `Start LearnTrade.command` | Right-click it, choose **Open**, then **Open** again |
   | Linux | `start.sh` | Right-click, **Properties**, allow running as a program |

3. **Your browser opens.** If it does not, go to `http://localhost:8787`.

To stop LearnTrade, close the starter window.

**On the first screen, choose one:** **Upload holdings** to see your portfolio straight away, **Choose stocks** to follow a market, or **Start the demo** to look around with made-up companies.

---

## My portfolio

Upload the holdings file from your broker: Zerodha (Kite or Console), Groww (stocks and mutual funds), or any CSV or Excel file with a name, symbol or ISIN and a quantity. You can upload stocks and funds together.

**Overview**
- Value, profit or loss, and how it is spread by type, sector and company size.
- **Needs attention**: one line for each stock or sector that is past a limit, far below its high, or no longer fits your reason for owning it.

**Decisions**
- **Before you trade**: what buying would do to your portfolio (size, limits, how much you already own through funds), what selling would cost (tax, charges, and whether waiting saves tax), or why a price moved.
- **Why you own it**: write your reason and what would prove you wrong. You are told when that happens.
- **Back inside the limits**: what it would take, with tax and charges.
- **Stocks worth a look**: stocks from the whole market that are in a buy zone with average or better quality. A place to start looking, not a tip.

**Returns & tax** (needs your trade history)
- Your return counting when money went in and out (XIRR), next to the same money put in the Nifty.
- This year's capital gains, estimated tax and lots about to turn long term.
- **You against the you who did nothing**: what each trading habit has cost or earned.

### Add your trade history

In Zerodha Console open **Reports > Tradebook**, download the stock and mutual-fund tradebooks (one file per year), and use **Add tradebook** under **Returns & tax**. For shares that were never "traded" (IPO, transfer, buyback), upload a small CSV with the columns `trade_date, symbol, trade_type, quantity, price`. LearnTrade tells you wherever the history does not add up to what you hold.

### Set your own limits

Copy `config/portfolio_policy.example.toml` to `data/portfolio/policy.toml` and change the numbers. Until then LearnTrade uses 15% per stock, 30% per sector and 50% in small and mid caps. The tax rates in it are for FY 2026-27; check them against current law.

### Sync from Zerodha Kite

Instead of uploading files, an AI assistant can fetch your holdings through Zerodha's own [Kite MCP server](https://github.com/zerodha/kite-mcp-server) and hand them over. LearnTrade never sees your Zerodha login. For Claude Code, run these two once, with your own folder in the second:

```bash
claude mcp add --transport http kite https://mcp.kite.trade/mcp
```

```bash
claude mcp add learntrade -- uv run --directory /path/to/LearnTrade learntrade mcp
```

Then say *"Sync my Kite portfolio into LearnTrade."* Kite asks you to log in once a day. Funds you imported from another file (Groww, for example) are kept.

---

## Ask

Type a question in your own words. LearnTrade has no AI of its own: it uses the one you already have, under your own sign-in, with no key to paste.

1. Install [Claude Code](https://code.claude.com/docs/en/setup) or [Codex](https://developers.openai.com/codex/cli).
2. In a terminal, sign in once: `claude`, or `codex login`.
3. Open **Ask** and press **Turn on Ask**.

- **What is sent:** your question, the conversation, and the holdings, values and tax figures needed to answer it. They go to Anthropic or OpenAI under your account, and only when you ask.
- **What it can do:** look things up in LearnTrade. It cannot trade, change anything, open your files, run commands or browse the web.
- **What it is told not to do:** tell you to buy or sell, or predict a price. It lays out tax, cost, size and your own reasons, and leaves the decision to you.
- AI answers can be wrong. The same figures are on **My portfolio** without any AI. Codex support has not been tried with a real Codex install yet.

---

## Stocks

Choose your market, type the stocks you care about (or pick the whole **Nifty 500** or **S&P 500**) and press **Download data and set up**. This takes about 10 minutes the first time. Press **Update data** once a week or so.

To check a stock that is not in your list, type its symbol in the search box and press Enter.

**Where a stock stands.** Trend, value, quality, growth, risk and size, each from 0 to 100 against the whole market (90 means higher than 90% of stocks). These are measured today, not predicted.

**Buy and sell zones.** Price levels to watch for three time frames, worked out from past prices, with a stop level and where today's price sits.

**Company results, analyst opinion, broker calls and headlines**, each with its source.

### Forecasts have to be earned

LearnTrade also trains a model and tests it on months it has never seen. The badge above the list says how that went:

| Badge | Meaning | What you see |
|---|---|---|
| **Looks useful** | Beat chance by more than the noise | The forecast |
| **Early signal** | Leans the right way, not yet solid | The forecast, toned down by half |
| **No proven edge** | Did not beat chance | No forecast; measured facts only |
| **Quick estimate** | No trained model yet | No forecast; press **Update data** |

The same goes for **Buy, Add, Trim** and **Sell**: they appear only if that rule held up on past prices. **So far no model has passed on the Nifty 500 or the S&P 500, and no zone rule on the Nifty 500**, so expect facts and price positions, not calls. The results are in [docs/STATUS.md](docs/STATUS.md).

### Longer history for US companies

The US regulator (SEC) publishes ten or more years of company results for free, but asks who is downloading. Copy `.env.example` to `.env`, fill in this line, then press **Update data**. It is sent to the SEC only.

```
LEARNTRADE_SEC_USER_AGENT=Your Name you@example.com
```

---

## In the terminal

Put `uv run learntrade` before each command, and add `--help` to see its options.

| Command | What it does |
|---|---|
| `serve --open` | Start the web page |
| `demo` | Create made-up data to try things with |
| `doctor` | Find setup problems and say how to fix them |
| **Portfolio** | |
| `portfolio import holdings.csv funds.xlsx` | Import holdings, or a tradebook |
| `portfolio show`, `portfolio refresh` | What you own; download the latest prices |
| `portfolio check` | What needs attention |
| `portfolio performance`, `portfolio tax` | Your real return; this year's capital gains |
| `portfolio ghost` | You against the you who did nothing |
| `portfolio before-buying TCS 20000` | What a purchase would do |
| `portfolio before-selling TCS 10` | What a sale would cost |
| `portfolio room` | How much more each stock could take before a limit |
| `portfolio waiting` | Tax saved by holding a little longer |
| `portfolio rebalance` | What it takes to get back inside your limits |
| `portfolio why TCS` | Why the price moved |
| `portfolio because TCS "Growing fast" --wrong-if "sales_growth below 8"` | Write down why you own it |
| `portfolio reasons` | Which of those reasons still hold |
| `portfolio decide TCS buy "why"`, `portfolio review` | Record a decision; see how past ones turned out |
| `portfolio ask "Can I sell TCS?"` | Ask in plain words |
| **Stocks** | |
| `rank --market XNSE` | The ranked list |
| `analyze XNSE:TCS` | One stock |
| `news pull`, `news show XNSE:TCS` | Fetch headlines; show them |
| **Testing** | |
| `evaluate --market XNSE` | Compare every model on days none has seen |
| `sweep --market XNSE` | Test many set-ups against one fixed pass rule |
| `zones test --market XNSE` | Test the buy and sell zones on past prices |

---

## Use it from Claude Code, Codex or another AI tool

LearnTrade is also an MCP server, so an assistant can look things up in it. It cannot place orders.

```bash
claude mcp add learntrade -- uv run --directory /path/to/LearnTrade learntrade mcp
```

```bash
codex mcp add learntrade -- uv run --directory /path/to/LearnTrade learntrade mcp
```

Other tools (Cursor, Claude Desktop) take the same command. Add `--ask-only` at the end to leave out every tool that changes your portfolio, trades or notes, or `--data-dir /some/folder` to use another data folder.

| You want | Tools |
|---|---|
| Your portfolio | `portfolio`, `portfolio_history`, `portfolio_checks`, `performance`, `tax_summary`, `ghost_portfolio` |
| Before a trade | `check_buy`, `check_sell`, `room_to_add`, `price_of_waiting`, `rebalance_ideas` |
| Reasons and decisions | `theses`, `save_thesis`, `close_thesis`, `log_decision`, `decision_review` |
| Bringing data in | `sync_portfolio`, `import_tradebook` |
| Stocks | `status`, `rank`, `stock`, `explain_move`, `reliability`, `evaluate` |

---

## Your data and privacy

- Everything is stored in the `data` folder next to the program. Delete the folder to erase everything.
- Prices, results and headlines come from free public sources, which see only the symbols, fund codes and company names being looked up.
- Nothing is sent to the developers.
- [Ask](#ask), and any AI tool you connect yourself, sees what it looks up.

---

## Something went wrong?

| Problem | What to do |
|---|---|
| The starter window closes at once | Open `logs/launcher.log`; it says why |
| The browser did not open | Go to `http://localhost:8787` |
| The port is already in use | LearnTrade is probably running in another window. Close that one |
| A download fails | Check your internet and the symbol, then try again in a few minutes. Free sources limit how fast you can download |
| It says it is busy updating | It does one job at a time. Wait a minute and refresh the page |
| Mac: "LightGBM needs the OpenMP library" | Run `brew install libomp`. The default model works without it |

For anything else, run `uv run learntrade doctor`.

---

## Demo video

<video src="docs/media/learntrade-demo.mp4" controls muted width="100%"></video>

[Watch the demo video](docs/media/learntrade-demo.mp4) (3 min 16 s). Real stocks and live data; only the portfolio file is made up. The page has been tidied since it was recorded.

## More

- [docs/STATUS.md](docs/STATUS.md): what is tested, what is new, what is missing, and the test results.
- [docs/TECHNICAL.md](docs/TECHNICAL.md): how it works, and how to change it.

Apache License 2.0 is proposed. A `LICENSE` file has not been added yet.
