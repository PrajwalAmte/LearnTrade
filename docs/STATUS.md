# What works, what is new, what is missing

Last checked against the code on 2026-12-26.

## Works, and has been used on real data

| Feature | What it does |
|---|---|
| Portfolio import | Zerodha, Groww or any CSV/Excel holdings file. Stocks are matched by ISIN, symbol or name, funds through the official AMFI list; anything unsure is reported as not found |
| Kite sync | Holdings and funds, through Zerodha's own Kite MCP server |
| Portfolio analysis | Value, profit, spread, concentration, and the last year of the current mix. Old files are corrected for later splits and bonuses |
| Needs attention, limits, rebalance | Your own limits, targets and stops, with tax and charges for each sale |
| Before you trade | Size, overlap with your funds, limits, tax, charges and room to add |
| Why it moved | The market's part and the stock's own part, with events and headlines from the same days |
| Ask with Claude Code | Only looks things up; answers come from LearnTrade's own figures. Tried live on a made-up portfolio |
| Prices, dividends, splits | Yahoo Finance; fund NAVs from mfapi.in |
| Company results | US: SEC filings with true filing dates. Elsewhere: Yahoo, about three years |
| Index lists | Nifty 500, 100, Midcap 150 and Smallcap 250 (today's members); S&P 500 (with join dates) |
| Where a stock stands | Trend, value, quality, growth, risk and size against the whole market |
| Buy and sell zones | Three time frames, with a stop level. Calls stay hidden until their rule passes a test |
| Analyst opinion, broker calls, headlines | Yahoo's analysis page and public news feeds |
| Models and their tests | Ridge, LightGBM and a LightGBM ranker, tested on unseen months (`evaluate`, `sweep`, `zones test`) |
| AI tools (MCP) | Every question above, from Claude Code or another MCP client |

## New: tested with made-up data only

| Feature | What has not been tried |
|---|---|
| Tradebook import, and trades from Kite | A real Zerodha export or a day with trades; tested with files in their format |
| Returns (XIRR), tax, waiting, "you who did nothing" | A real trade history |
| Reasons for owning, and the decision journal | Months of real use |
| Ask with Codex | A real Codex install |
| GDELT news source | A live download (it is off by default) |

## Not there

- Looking inside mutual funds (sector and size cover directly held stocks only).
- Demergers and mergers in the trade history. Enter them by hand in a small CSV.
- Exit loads, depository charges, surcharge and carried-forward losses in the tax and cost estimates.
- Companies that left an index, unless you import a full membership history.
- Results alerts, intraday prices, and placing orders.

---

## Test results

These are the reason LearnTrade shows facts and price positions instead of forecasts and calls. "Rank IC" is how well a ranking matched what happened next: 0 is chance, and 0.02 to 0.05 would be useful.

### Models on the Nifty 500 (2026-11-23)

499 stocks, prices from June 2018, today's index list. 20 set-ups: four groups (whole list, Nifty 100, Midcap 150, Smallcap 250), one and three months ahead, with and without company results, using ridge, plus LightGBM on the whole list.

**0 of 20 passed** the fixed rule (rank IC of 0.02 or more in walk-forward tests, t of 2 or more, and above zero on the untouched last months). About 0.5 would pass by luck.

- Company results raised the walk-forward score in 9 of 10 pairs, and three set-ups cleared that bar (Smallcap 250 at one month: +0.052, t 3.05; Midcap 150 at one month: +0.041, t 2.22). All three were negative on the untouched last six months.
- Prices alone showed nothing in any group.

### Models on the S&P 500 (2026-11-20)

503 stocks, SEC filings with true dates, 2023-09 to 2026-10. Untouched months: 2026-05-04 to 2026-10-22.

| Model | Prices only | Prices and company results |
|---|---|---|
| Ridge | -0.078 | -0.071 |
| LightGBM | -0.053 | -0.046 |
| LightGBM ranker | -0.049 | -0.024 |

No edge on either set of inputs.

### Buy and sell zones on the Nifty 500 (2026-11-30)

483 stocks, November 2023 to November 2026. Return above the Nifty 50 over the next 10, 30 or 120 trading days, compared with the average stock on the same day.

| Rule | Cases | Beat the Nifty (ordinary day) | Edge | t |
|---|---|---|---|---|
| Short term, buy zone | 3,143 | 51% (48%) | +0.11% | 0.14 |
| Short term, sell zone | 16,742 | 52% (52%) | +0.21% | 0.43 |
| Swing, buy zone | 5,076 | 48% (49%) | -0.35% | -0.2 |
| Swing, sell zone | 9,848 | 49% (51%) | -0.33% | -0.21 |
| Long term, buy zone | 12,332 | 51% (51%) | +0.48% | 0.04 |
| Long term, sell zone | 9,294 | 49% (49%) | -0.19% | -0.02 |

**No rule showed an edge**, so no Buy, Add, Trim or Sell is shown. The zones are levels to watch.

### Limits of these tests

- There is one untouched period. A different one could give a different answer.
- Companies that left the index are missing, which flatters old results a little.
- Free prices can be late, adjusted differently, or missing for delisted companies.
- Outside the USA, company results start around 2022, so earlier test periods ran without them.
