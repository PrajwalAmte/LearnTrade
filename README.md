# LearnTrade

**A free tool that looks at a list of stocks and tells you which ones look relatively stronger or weaker right now, and how sure it is.**

It runs on your own computer. It does not buy or sell anything. It does not need an account, a subscription or a credit card.

*LearnTrade gives information, not financial advice.*

---

## What it does, in plain words

1. You give it a list of stocks you care about (for example, 10 to 50 companies).
2. It downloads their past prices (for free) and recent news headlines.
3. It also reads each company's financials (earnings, valuation, profitability, growth) when they are available.
4. It looks for patterns in the price history and financials, tests whether those patterns would have worked in the past, and learns from them.
5. It shows you a ranked list: strongest outlook at the top, weakest at the bottom, with a short plain-English explanation for each stock.

It works for **any country's stock market** that has a market profile (India, USA, UK, Germany, Japan, Australia and more are included).

## What it is not

- It does not trade for you or touch your broker account. You stay in control.
- It does not read social media. News is headlines only.
- It does not send your data anywhere on its own. Everything stays in the `data` folder on your computer. The one exception is a choice you make: if you turn on [Ask](#ask-about-your-portfolio), your question and the figures needed to answer it go to the AI tool you connect.

**What is finished and what is only planned?** See [docs/STATUS.md](docs/STATUS.md). It lists every feature as tested, experimental or not built yet, so you are never promised something that does not exist.

---

## Install (3 steps, no coding)

You need a Windows, Mac or Linux computer, about 2 GB of free space and an internet connection the first time.

### Step 1: Download

On the project's GitHub page, click the green **Code** button, then **Download ZIP**. Unzip it anywhere (your Documents folder is fine).

### Step 2: Double-click the starter for your computer

| Your computer | Double-click this file | If it says "blocked" or "unknown developer" |
|---|---|---|
| Windows | `Start LearnTrade.bat` | Click **More info**, then **Run anyway** |
| Mac | `Start LearnTrade.command` | Right-click the file, choose **Open**, then **Open** again (only the first time) |
| Linux | `start.sh` | Right-click, Properties, allow running as a program |

The first start takes a few minutes while it sets itself up. You will see a window with text scrolling; that is normal. Later starts take a few seconds.

### Step 3: Your web browser opens by itself

If it does not, type `http://localhost:8787` in your browser's address bar.

To stop LearnTrade, close the black starter window.

---

## Using it

### First time: pick one of two options

**Try the demo.** Click **Start the demo**. It creates 50 made-up stocks so you can look around safely. It takes about a minute and needs no internet. The page shows a "Demo" badge so you never mistake it for real data.

**Use real stocks.**
1. Choose your country's stock market.
2. Type the stock symbols you care about, separated by commas (one is enough in India and the USA; other markets need at least 8). Use the short code, like `RELIANCE, TCS, INFY, HDFCBANK` for India or `AAPL, MSFT, GOOGL, AMZN` for the USA.
3. Click **Download data and set up** and wait. The first time takes a few minutes (it downloads three years of prices and trains itself).

In India you can skip typing: click **Use the Nifty 500**. It covers large, mid and small companies, so the model learns from companies like the ones most people actually hold, not only the biggest 30 or 50. It takes 10 to 15 minutes the first time.

In the USA you can skip typing: click **Use the whole S&P 500**. It loads all ~500 companies together with the date each one joined the index (a few minutes longer the first time).

### The main screen

The **Stocks** page opens straight on your ranked list. Along the top: choose the market, pick how far ahead to look (1 week, 1 month or 3 months), and use the search box to filter your list, or type any symbol and press Enter to check a stock that is not in it. Click any column heading to sort. A strip above the list says in one line how well the model has worked in testing; **Details** shows why and the numbers behind it.

| Column | What it means |
|---|---|
| **Outlook** | How much better or worse than the overall market this stock is expected to do over the chosen period. `+2%` means "expected to beat the market by about 2%". Shown only when testing found an edge. |
| **Beats market** | The estimated chance the stock does better than the market index over the period. 53% is only slightly better than a coin flip, and that is typical. In a falling market a stock can beat the market and still lose money. Shown only when testing found an edge. |
| **Swings** | How much the stock typically moves in a year. Higher means a rougher ride. |
| **Trend, Value, Quality, Risk** | Where the stock stands against the whole market, as a bar and a number from 0 to 100 (90 means higher than 90% of stocks). Always shown, because they are measured today, not predicted. Hover the **?** next to a heading for what it measures. |

Click a stock to open its page, which has three tabs: **Overview** (the price chart with the buy and sell zones drawn on it, and a card for each time frame; tap a card to show that time frame's zones on the chart), **Fundamentals** (the market profile and company financials) and **Opinions & news** (analyst consensus, broker calls and headlines). The browser's Back button works as you would expect, and every page has its own address, so you can bookmark a stock.

On a phone the list becomes compact cards. The sun icon at the top right switches between light and dark.

### My portfolio

Click **My portfolio** (top right), or **Analyse my portfolio** on the first screen, and upload the holdings file from your broker. You do not need to set up a stock list first.

- **Which files:** Zerodha (Kite holdings CSV, or the Console holdings Excel file with its stocks and mutual-funds sheets), Groww (stocks and mutual funds statements), or any CSV or Excel file with a name, symbol or ISIN column and a quantity column. You can upload a stocks file and a funds file together.
- **What it does:** finds each holding (NSE/BSE symbols by ISIN, symbol or name; mutual funds through AMFI's official scheme list), downloads prices and daily fund NAVs, and shows:
  - value today, what you paid, and profit or loss, per holding and in total
  - what you own: Indian stocks, equity funds, gold, silver, debt, international
  - your directly held stocks by sector and by company size (large, mid, small)
  - concentration: your biggest holding, your top five, and how many equal-sized holdings the portfolio behaves like
  - the last year for your current mix: return, how much it swings, its worst fall, and holdings that move almost in step
  - **Needs attention:** one line for each stock or sector that is past a limit, far below its high, or no longer fits the reason you gave for owning it, for example "46% below your cost (limit 25%)". Other plain facts are under **Also worth knowing**. These describe your portfolio; they are not advice to buy or sell.
- **Three tabs:** **Overview** has the points above, your holdings (the 10 largest first) and how they are spread. **Decisions** has the checks before you trade, your reasons for owning each stock, and what it would take to get back inside the limits. **Returns & tax** needs your tradebook (see [below](#managing-your-portfolio)).
- **Limits:** the page uses LearnTrade's built-in limits until you set your own. Copy `config/portfolio_policy.example.toml` to `data/portfolio/policy.toml` and change the numbers.
- **Splits and bonuses:** if your file was exported before a split or bonus (for example HDFC Bank's 1:1 bonus in August 2025), the quantity and cost are put on today's basis automatically, and the page says so.
- **Not yet:** LearnTrade cannot see inside mutual funds, so the sector and size breakdown covers stocks you hold directly. Click **Update prices** to refresh.

From a terminal: `uv run learntrade portfolio import holdings.csv funds.xlsx`, then `uv run learntrade portfolio show`.

**Sync straight from Zerodha Kite (preview).** Instead of downloading a file, you can have an AI assistant fetch your holdings from Zerodha's own [Kite MCP server](https://github.com/zerodha/kite-mcp-server) (free, read-only: it cannot place orders) and hand them to LearnTrade. LearnTrade never sees your Zerodha login. In Claude Code:

```bash
claude mcp add --transport http kite https://mcp.kite.trade/mcp
claude mcp add learntrade -- uv run --directory /path/to/LearnTrade learntrade mcp
```

Then ask *"Sync my Kite portfolio into LearnTrade and analyse it."* The assistant asks you to log in to Kite once a day, fetches your holdings, funds, positions and today's trades, and passes them to LearnTrade's `sync_portfolio` tool. Kite only knows funds bought through Zerodha Coin, so funds you imported earlier from another file (for example Groww) are kept. Each sync or import also saves a dated snapshot, so `portfolio_history` can show how the portfolio changed. A saved JSON of Kite data also works from a terminal: `uv run learntrade portfolio sync-kite kite.json`.

### Managing your portfolio

These work from your holdings, your trade history and your own rules. They use no forecasts.

**First, add your trade history once.** In Zerodha Console open **Reports > Tradebook**, download the equity and mutual-fund tradebooks (one file per year, as far back as you have traded) and upload them with **Add tradebook** under **My portfolio > Returns & tax**, or run `uv run learntrade portfolio import tradebook-2025.csv`. Kite syncs add each day's new trades. For things Zerodha does not list as trades (IPO allotments, buybacks, transfers), upload a small CSV of your own with the columns `trade_date, symbol, trade_type, quantity, price`. LearnTrade tells you wherever the history does not add up to what you hold.

| What you get | Terminal | Notes |
|---|---|---|
| Returns that count when money went in and out (XIRR), and the same money put into the Nifty 50 and Nifty 500 | `portfolio performance` | Needs trade history. Dividends are estimated from price-source data |
| Capital gains for the financial year, estimated tax, exemption left, lots about to turn long term, lots at a loss | `portfolio tax` | First in, first out. An estimate, not a tax return |
| What needs attention under your limits, targets and stops, with new items marked | `portfolio check` | Run it daily |
| What it would take to get back inside your limits and targets, with tax and charges per sale, and where new money should go | `portfolio rebalance --new-cash 20000` | A calculation, not a recommendation |
| A journal of why you bought or sold, scored later against the Nifty | `portfolio decide TCS buy "why"`, `portfolio review` | Says little until you have about 20 entries |
| **Before you buy:** how big it would be, what a 20% move in it would do to your whole portfolio, and how much of it you already own through your funds | `portfolio before-buying TCS 20000` | Overlap is measured from a year of daily moves, not from fund holdings |
| **Before you sell:** proceeds, tax, charges, whether waiting saves tax, and your own reason for owning it | `portfolio before-selling TCS 10` | Without trade history it gives both possible taxes |
| **Why it moved:** the market's part, the stock's own part, whether that is unusual for it, and events and headlines from the same days | `portfolio why TCS` | Headlines are possible causes, not proof |
| **What can I add?** How much more each stock could take before a limit is hit | `portfolio room` | Room under your limits, not a tip |
| **The price of waiting:** tax saved by holding until a lot counts as long term, and the price fall that would cancel it out | `portfolio waiting` | Needs trade history |
| **You against the you who did nothing:** every share you sold is kept alive, so each habit (selling winners, selling losers, buying after a fall, keeping losers) gets a price in rupees | `portfolio ghost` | Needs trade history. Mostly luck below about 20 trades, and it says so |
| **Why you own it:** write your reason and what would prove you wrong; you are told when that happens, whatever the price is doing | `portfolio because TCS "Growing fast" --wrong-if "sales_growth below 8"`, `portfolio reasons` | Company figures change only when results come out |

Put `uv run learntrade` before each command. All of these except the journal also appear on the **My portfolio** web page.

### Ask about your portfolio

Open **Ask** at the top of the page (or run `uv run learntrade portfolio ask "can I sell TCS?"`) and type a question in your own words: *"What can I add?"*, *"Why is this stock falling?"*, *"Can I sell this?"*, *"Explain my portfolio like I am new to this."* Choose **Explain terms** if you are new to investing, or **Keep it brief** if you are not.

LearnTrade has no AI of its own. It uses the AI tool you already have, under your own sign-in, so there is no key to paste:

1. Install [Claude Code](https://code.claude.com/docs/en/setup) or [Codex](https://developers.openai.com/codex/cli).
2. Open a terminal and sign in once: type `claude`, or `codex login`.
3. Open **Ask** and press **Turn on Ask**.

- **What is sent:** your question, the conversation so far, and the holdings, values and tax figures looked up to answer it. They go to Anthropic (Claude Code) or OpenAI (Codex) under your account, and count towards your plan. None of it is sent until you ask.
- **Speed:** opening Ask starts Claude Code in the background, and it stays open for ten minutes after your last question (it uses about 400 MB of memory meanwhile), so follow-up questions are answered sooner. It starts afresh when your holdings, prices, limits or notes change. Codex starts again for each question. The conversation stays in the browser tab, also after a reload, until you press **Start over** or close the tab.
- **What it can do:** only look things up in LearnTrade. It cannot trade, change your portfolio or notes, open your files, run commands or browse the web. News searches go through LearnTrade and send only the company's name.
- **What it is told not to do:** tell you to buy or sell, or predict a price. LearnTrade has not found a rule that predicts well enough, so it lays out the tax, cost, size, overlap and your own reasons, and leaves the decision to you.
- AI answers can be wrong. The same figures are on **My portfolio** without any AI, so you can check them there.
- Answering takes about 10 to 25 seconds. **Codex support is new and has not been tried against a real Codex install yet.**

**Set your own rules.** Copy `config/portfolio_policy.example.toml` to `data/portfolio/policy.toml` and edit the limits, target mix, stop levels and your tax slab. Without it, starting limits are used (15% per stock, 30% per sector, 50% in small and mid caps) and no target mix. The tax rates in it are for FY 2026-27: check them against current law.

### How every stock gets scored: the market-wide model

LearnTrade does not learn only from your list. For India it learns from the whole **Nifty 500** (large, mid and small companies), and for the USA from the **S&P 500**; your own list and your portfolio are then measured against that market. This is why a small company is not "too different from your list to score": the model has seen thousands of companies like it. Adding a stock to your list never needs retraining. The first setup downloads about 500 stocks (around 10 minutes, once); updates after that are faster. Other markets without a built-in index learn from your own list.

**Where it stands against the market.** Every stock's page shows six plain measurements, as percentiles against that market (90 means higher than 90% of the stocks): price trend over the last year, value (how cheap for its earnings and assets), quality (profit, cash flow, low debt), growth (sales and profit), risk (swings and falls) and size. These are measured today, not predicted, so they are always shown, for funds and ETFs too (trend and risk only). When no forecast is shown, the ranking table shows trend, value, quality and risk instead.

### Buy and sell zones, and when a call is shown

Every stock page has a **Buy and sell zones** card for three time frames: short term (about 2 weeks), swing (about 6 weeks) and long term (about 6 months). Each shows a buy zone, a sell zone and a stop level as price ranges, plus where today's price sits, in neutral words such as **Near the top of its range**, **Mid-range** or **Near its 10-day low**, with the reasons one tap away ("Why").

- **A call has to be earned.** **Buy, Add, Trim** or **Sell** appears only when that rule held up on past prices. If the rule showed no edge, only a slight one, or has not been tested, no call is shown and the page says why. In the last test on the Nifty 500 no rule passed, so expect to see positions, not calls.

- **Where the zones come from.** They are worked out from past prices only, and every definition is stated on the page. Short term: the last 10 days' low and high. Swing: a pullback to the 50-day average in an uptrend, up to the 60-day high. Long term: the cheapest and dearest parts of the stock's own 3-year price range. Distances scale with how much the stock normally moves in a day, so a calm stock gets a narrow zone and a wild one a wide zone.
- **Your own position counts.** If you imported your portfolio, the reasons for a stock you own mention how much of the portfolio it is, and how far you are from your cost. A holding above 15% of your portfolio never gets an "Add", even from a proven rule.
- **Every rule shows how it did in the past.** LearnTrade tests each rule on years of prices ("when a stock was in its swing buy zone, how often did it beat the market over the next 30 trading days, compared with an ordinary day?") and prints the answer: *Held up in testing*, *Slight edge in testing, not conclusive*, *No proven edge in testing* or *Not tested yet*. A zone is a level to watch, not a forecast. The test result for your market is refreshed by **Update data**, or run `uv run learntrade zones test --market XNSE`.
- **My portfolio** groups your holdings by where each price sits in its own history (up to 3 years), with any proven calls first, and has a **Stocks worth a look** list: stocks from the whole Nifty 500 (or S&P 500) that are in a buy zone right now with average or better quality. They are places to start looking, with the rule's past record beside each.
- **What others say.** The stock page also shows analyst opinion from outside sources, with names and dates: how many analysts rate it buy, hold or sell and their average target (from the public Yahoo Finance analysis page; it is a website, so it can be unavailable), and brokerage calls found in news headlines ("Motilal Oswal: Buy, target Rs 4,700", with a link to the article). Targets are opinions and tend to be optimistic; LearnTrade has not checked them and they never change its own calls.

These are descriptions and signals for your own use, shown with their evidence. They are not personal advice, LearnTrade never places orders, and in some countries (India's SEBI rules, for example) publishing buy and sell recommendations to other people needs a licence, so do not pass them on as recommendations.

### Check any single stock

Not in your list? Type its short symbol into **Check any single stock**. LearnTrade fetches its prices and shows where it would rank compared with your list (for example "would rank 12 of 31").

### How well it has worked

Above the list, a box says how the model did when it was tested on past data, in plain words:

| Label | What it means |
|---|---|
| **Looks useful** | The ranking beat chance in testing, and the edge is bigger than the noise |
| **Early signal** | The ranking leans the right way; more history will show how solid it is |
| **Not working here** | For this group of stocks the ranking did not beat chance. More stocks or a longer history often helps |
| **Quick estimate** | No trained model yet; the order reflects recent price moves. Tap **Update data** to train one |

**Numbers only appear when they are earned.** If testing found no edge ("Not working here" or "Quick estimate"), LearnTrade does not show an outlook, a "chance it beats the market" or a "would rank N of M". You still see your list in the model's score order, how much each stock moves, its financials and news, and the page says plainly why the forecast is hidden. With an "Early signal" the numbers are shown but toned down by half; with "Looks useful" they are shown in full.

Two more cases never get a score:

- **Funds and indices** (gold or silver ETFs, index funds): they are not companies, so they get measured facts only (returns, volatility, worst fall from a high).
- **Stocks unlike your list**: when you check a stock that is much smaller or much more volatile than every stock the model learned from (for example a small-cap checked against a list of large caps), it says so and does not score it.

Open **Why, and the numbers behind it** to see the details. The most useful number is the **final untouched test**: the most recent months are kept aside and never used for learning, so it shows how the model did on data it had not seen.

### Stock lists and history

When a stock list is today's list, companies that dropped out of an index in the past are missing from the history, which can make old results look a little rosier than they were. LearnTrade handles this for you where it can:

- **S&P 500:** the **Use the whole S&P 500** button (or `uv run learntrade universe fetch-index SP500`) loads every member with its join date, so a stock is only used from the day it actually joined.
- **Any market:** if you have a file of index membership over time, import it with `uv run learntrade universe import file.csv --mic XNSE --date-column date` (one row per date and symbol), or with `--added-column` if it lists the date each stock joined. LearnTrade then uses "who was in the index on that date" for training and testing.
- The box above the list tells you which basis was used.

### Keeping it fresh

Click **Update data** now and then (for example once a week). It fetches the latest prices and news and re-trains. The demo cannot be updated because its data is made up.

---

## Getting the most from it

- **Use it to compare.** The ranking shows which stocks look stronger than the others in your list, which is a good way to build a shortlist.
- **Use 30 or more stocks.** Comparisons get steadier with a bigger list, and the "How well it has worked" box will tell you when it is on solid ground.
- **Look at the typical range** as well as the outlook. It shows how much a stock can swing either way.
- **Refresh weekly.** **Update data** keeps prices and news current and re-trains the model.

---

## Company financials

When you set up real stocks, LearnTrade downloads each company's annual and quarterly results (free source) and uses valuation, profitability and growth alongside the price patterns. Each stock's page shows the main numbers. A result only counts from a safe delay after the period ends (60 to 90 days), so the tool never uses a number before the market could have known it. Outside the USA the free source covers about three years, so there it adds context and a small boost, not a guarantee.

**Deeper history for US stocks (recommended).** The US regulator, the SEC, publishes every company's filings for free, with the exact date each one came out and ten or more years of history. To use it, tell the SEC who is asking (they require a name and email so they can contact you if your computer sends too many requests). Add this line to your `.env` file (copy `.env.example` to `.env` first):

```
LEARNTRADE_SEC_USER_AGENT=Your Name your.email@example.com
```

Then press **Update data** (or run `uv run learntrade data pull --market XNYS --capabilities fundamentals,corporate_actions`). Your email is only sent to the SEC in the request header, nowhere else. Without this line LearnTrade quietly uses the three-year free source instead. Stock splits are taken into account, so per-share numbers line up with prices.

## News

When you set up real stocks, LearnTrade also fetches recent headlines for each one (free sources). They appear on each stock's page. Headlines mentioning earnings, dividends or similar events are flagged for extra attention in the optional AI research step (see [Connect an AI model](#connect-an-ai-model-optional)). News is not yet part of the numbers behind the ranking; it is there to give you context.

---

## Connect an AI model (optional)

The ranking, the numbers and the web page work **without any AI account**. Connecting an AI model adds two extras that you run from a terminal (the web page does not use it yet):

- **A written second opinion on one stock:** `uv run learntrade analyze TCS --horizon swing_20d` (use your own symbol). The AI reads the numbers and recent headlines and writes a short case for and against.
- **Reading headlines for key events** (earnings, dividends and similar): `uv run learntrade news extract`

This part is newer than the rest and has only been tested with stand-in responses, not a live AI service, so treat it as a preview.

### Step 1: Get a key (or use a local model)

| You have | What to use |
|---|---|
| An OpenAI key, or any service that copies OpenAI's format (OpenRouter, Azure, LM Studio, vLLM) | provider `openai_compatible` |
| An Anthropic (Claude) key | provider `anthropic` |
| Nothing to pay for, and a computer that can run [Ollama](https://ollama.com) | provider `ollama` (no key needed; Ollama must be running) |

### Step 2: Put the key in the `.env` file

In the LearnTrade folder, copy `.env.example` to a new file named `.env` (the dot at the start is part of the name), open it in any text editor, and fill in the line for your service:

```
LEARNTRADE_OPENAI_API_KEY=sk-...your key...
# Only for services other than OpenAI itself, for example OpenRouter:
LEARNTRADE_OPENAI_BASE_URL=https://openrouter.ai/api/v1

LEARNTRADE_ANTHROPIC_API_KEY=...your key...
```

Keys stay on your computer. Never put them in `learntrade.toml`.

### Step 3: Switch it on and choose the model

Copy `config/learntrade.example.toml` to `config/learntrade.toml`, then edit the `[llm]` part:

```toml
[llm]
enabled = true
budget_usd_per_run = 1.00     # a spending cap per run
budget_usd_per_day = 5.00     # a spending cap per day

[llm.models.extract]          # reads headlines (cheap model is fine)
provider = "openai_compatible"
model    = "gpt-4o-mini"

[llm.models.research]         # writes the for/against case
provider = "openai_compatible"
model    = "gpt-4o"

[llm.models.escalation]       # a second look when the first one is unsure
provider = "openai_compatible"
model    = "gpt-4o"
```

Use the same provider for all three parts if you only have one key. The example file points the third part at Anthropic, so change it unless you have an Anthropic key too. For a local model, use `provider = "ollama"` and `model = "llama3.1"` (any model you have pulled).

### Step 4: Try it

```bash
uv run learntrade analyze TCS
```

If it says the AI is switched off, check that `enabled = true` is saved in `config/learntrade.toml`. If it reports a missing or rejected key, re-check `.env` (no spaces or quotes around the key). The budget caps stop it from spending more than you set.

---

## Use LearnTrade from Claude Code, Codex or another AI tool (MCP)

LearnTrade can run as an **MCP server**, which lets an AI coding assistant ask it questions directly ("which stocks in my list look strongest, and how reliable is that ranking?") instead of reading terminal text. It cannot place orders and cannot change your stock lists or models. The tools that write anything write only on your computer: `stock`, `check_buy` and `explain_move` with `download=True`, `sync_portfolio`, `import_tradebook`, `log_decision`, `save_thesis`, `close_thesis` and `portfolio_checks` (which remembers what it showed). Add `--ask-only` after `learntrade mcp` to leave out every tool that changes your portfolio, trades or notes.

What the assistant can ask:

| Tool | What it returns |
|---|---|
| `status` | Which markets have data (and how fresh), which models are trained |
| `rank` | The ranked list for a market, strongest first, with the reliability verdict |
| `stock` | One company: forecast, key financials, recent headlines, reliability. A stock outside your list is only fetched if the assistant passes `download=True` |
| `reliability` | How well the ranking has worked in testing |
| `evaluate` | The out-of-sample comparison of all models (can take a few minutes on big lists) |
| `portfolio` | Your imported holdings: value, profit/loss, allocation, concentration, last-year risk and "worth knowing" facts |
| `sync_portfolio` | Saves holdings the assistant fetched from Zerodha's Kite MCP server (see [My portfolio](#my-portfolio)). Writes locally; the previous portfolio stays in the dated snapshots |
| `portfolio_history` | The dated snapshots of your portfolio and the trades recorded from Kite syncs |
| `import_tradebook` | Adds Console tradebook files on your computer to the trade history |
| `performance`, `tax_summary`, `portfolio_checks`, `rebalance_ideas` | The same figures as [Managing your portfolio](#managing-your-portfolio) |
| `log_decision`, `decision_review` | Records why you made a decision, and scores past ones |
| `room_to_add`, `check_buy`, `check_sell`, `price_of_waiting` | Before a trade: room under your limits, size and overlap, tax and charges, whether waiting pays |
| `explain_move` | Why a price moved: the market's part, the stock's own part, events and headlines |
| `ghost_portfolio` | What your past trading habits cost or earned against doing nothing |
| `theses`, `save_thesis`, `close_thesis` | Why you own things, and which reasons no longer hold |

Set up your data first with the web page (so there is something to ask about), then connect the assistant. Replace `/path/to/LearnTrade` with the folder you unzipped.

**Claude Code**

```bash
claude mcp add learntrade -- uv run --directory /path/to/LearnTrade learntrade mcp
```

**Codex**

```bash
codex mcp add learntrade -- uv run --directory /path/to/LearnTrade learntrade mcp
```

or add this to `~/.codex/config.toml`:

```toml
[mcp_servers.learntrade]
command = "uv"
args = ["run", "--directory", "/path/to/LearnTrade", "learntrade", "mcp"]
```

**Other MCP tools** (Cursor, Claude Desktop, and so on) take the same command: `uv run --directory /path/to/LearnTrade learntrade mcp`.

By default it reads the `data` folder inside the LearnTrade folder. To point it somewhere else, add `--data-dir /some/folder` after `learntrade mcp`. Then ask your assistant something like *"Use LearnTrade to show the ranking for XNSE and tell me how reliable it is."* If the web page is in the middle of updating data, a tool may say the data is busy; ask again in a minute.

---

## Something went wrong?

| Problem | What to do |
|---|---|
| The starter window closes instantly | Open the `logs` folder and read `launcher.log`, or ask for help (see below) and include that file |
| The browser did not open | Type `http://localhost:8787` in the address bar |
| It says the port is already in use | LearnTrade may already be running in another window. Close that one, or restart your computer |
| "Download data" fails | Check your internet connection and that the symbols are correct. Free data sources sometimes limit how fast you can download, so try again in a few minutes |
| It says it is busy updating | Wait a minute and refresh the page. It does one job at a time |
| A stock is missing | The symbol may be wrong. Check it on your broker's app or a finance website |
| Mac: "LightGBM needs the OpenMP library" | Open Terminal and run `brew install libomp`. The default model works without it |

For a health check, open a terminal in the folder and run `uv run learntrade doctor`. It explains any problems in plain language.

---

## Your data and privacy

- Everything is stored in the `data` folder next to the program. Delete the folder to erase everything.
- Prices and headlines are downloaded from free public sources. Only the stock symbols you typed are used to request them.
- Nothing about you or your stocks is sent to the developers.
- [Ask](#ask-about-your-portfolio) is off until you turn it on. When you ask something, your question and the portfolio figures needed to answer it are sent to the AI tool you chose, under your own account with its maker. An AI tool you connect yourself through MCP sees whatever it looks up in the same way.

---

## Words you may meet

| Term | Plain meaning |
|---|---|
| Ticker / symbol | The short code of a company on an exchange, like `TCS` |
| Market / exchange | The place where stocks trade, like the NSE in India |
| Benchmark | A reference index (such as Nifty 50). "Outlook vs. the market" is measured against it |
| Probability | A chance between 0% and 100% |
| Training | The tool studying past prices to learn patterns |

---

## For developers and the technically curious

The full technical documentation (architecture, command-line usage, adding a new country, configuration, testing methodology, roadmap) is in [docs/TECHNICAL.md](docs/TECHNICAL.md). A few useful commands:

```bash
uv run learntrade --help          # all commands
uv run learntrade news pull       # fetch headlines
uv run learntrade rank            # ranked list in the terminal
uv run learntrade evaluate --market XNSE   # fair, out-of-sample comparison of all models
uv run learntrade sweep --market XNSE --groups all,NIFTY100,NIFTYMIDCAP150,NIFTYSMALLCAP250
                                           # test many setups against one fixed pass rule
uv run pytest                    # run the test suite
```

Note that parts of the technical document describe the long-term plan; the browser screens described above are what is available today.

## Demo video

<video src="docs/media/learntrade-demo.mp4" controls muted width="100%"></video>

[Watch the demo video](docs/media/learntrade-demo.mp4) (3 min 16 s). One continuous recording on real listed stocks and live data: install, choose a market, type stock symbols, the real setup (long waits sped up), the ranked list, a stock's buy and sell zones, then a holdings file upload and the portfolio view. Only the portfolio file is made up.

## License

Apache License 2.0 is proposed. A `LICENSE` file has not been added to the project yet.
