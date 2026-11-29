# Atlantic Momentum & Gold: a momentum strategy on the Portuguese stock market

Course project for 2270 Financial Modeling (Nova SBE, Dec 2026).

**The rule.** On the first trading day of every January we look at the
companies in the PSI index at that moment, rank them by their price return in
the previous calendar year, and buy the 5 best (17% each). The remaining 15%
goes into gold (Xetra-Gold, in euros). Nothing changes until next January.
Main comparison: the strategy with dividends reinvested against all PSI
members in equal parts, also with dividends (built from the same Yahoo data,
because no PSI total return index is available through an API). Second view:
both without dividends (PSI price index, `PSI20.LS`).
Period: Jan 2016 to 30 Oct 2026.

## How to run the notebook (Google Colab)

1. Open `notebooks/PSI_top5_backtest.ipynb` (the notebook handed in) in
   Google Colab (File > Upload notebook). The `F1` to `F4` notebooks are the
   intermediate checkpoints.
2. Runtime > Run all. Everything downloads from the internet (Yahoo Finance
   and the ECB); there are no data files.

## The app (Streamlit)

`streamlit_app.py` (fund name: Atlantic Momentum & Gold) is for the prospectus
client: what would have happened to their money with the strategy, compared
with the market and a bank deposit (3-month Euribor). The client chooses the
amount, the start date, a monthly top-up and the day on which to look at the
money; the strategy rule itself is fixed. The app also shows the portfolio on
that day, the stocks held each year, every possible entry month after 1, 3
and 5 years, the measures with a glossary, an Excel download, and English or
Portuguese. Logo files are in `assets/`; the theme is in `.streamlit/config.toml`. It uses the same engine as the notebook (with 10,000 euros from the
first trading day of 2016 and no top-ups it shows the notebook's backtest x
10,000; `tests/test_app.py` checks this).

Run it on your computer: `pip install -r requirements.txt`, then
`streamlit run streamlit_app.py`.

Publish it (Streamlit Community Cloud, free, about 5 minutes):

1. Go to share.streamlit.io and sign in with the GitHub account that owns
   this repository.
2. Click *Create app* > *Deploy a public app from GitHub*.
3. Repository `joaocbotelho/Atlantic_Momentum_and_Gold`, branch `main`, main file
   `streamlit_app.py`. Python 3.11 or later.
4. Click *Deploy*. The first load downloads the data (about a minute); after
   that the data is kept for 24 hours.
5. Put the app's link in the prospectus and in this README.

Live app: https://atlantic-momentum-gold.streamlit.app

## How the code is organised

| Folder / file | What it does |
| --- | --- |
| `psi_top5/config.py` | every assumption (dates, weights, costs, tickers) |
| `psi_top5/constituents.py` | PSI members each January, with sources |
| `psi_top5/data.py` | downloads prices and the risk-free rate, checks quality |
| `psi_top5/strategy.py` | the momentum rule: which 5 stocks each January |
| `psi_top5/backtest.py` | daily portfolio value, rebalancing, transaction costs |
| `psi_top5/metrics.py` | performance measures, their assumptions and an Excel check file |
| `psi_top5/investor.py` | one client's money: entry date, amount, monthly top-ups, IRR, bank deposit, every entry month (used by the app) |
| `psi_top5/app_text.py` | the app's Portuguese texts and glossary |
| `streamlit_app.py` | the app |
| `psi_top5/sensitivity.py` | reruns the backtest changing one assumption at a time |
| `psi_top5/plots.py` | charts |
| `notebooks/` | Colab notebooks, generated from the code (do not edit by hand) |
| `tools/build_notebook.py` | regenerates the notebooks from `psi_top5/` |
| `tests/` | automatic checks with made-up data and hand-computed answers |

The notebook contains an exact copy of the files in `psi_top5/`, so it runs
in a fresh Colab on its own. After changing any file in `psi_top5/`, run:

```
python tools/build_notebook.py
python -m pytest
```

## Status

Phases 1 to 5 done and merged. Phase 6 (Streamlit app) in review.
