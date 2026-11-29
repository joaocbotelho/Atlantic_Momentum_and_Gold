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

## How the code is organised

| Folder / file | What it does |
| --- | --- |
| `psi_top5/config.py` | every assumption (dates, weights, costs, tickers) |
| `psi_top5/constituents.py` | PSI members each January, with sources |
| `psi_top5/data.py` | downloads prices and the risk-free rate, checks quality |
| `psi_top5/strategy.py` | the momentum rule: which 5 stocks each January |
| `psi_top5/backtest.py` | daily portfolio value, rebalancing, transaction costs |
| `psi_top5/metrics.py` | performance measures, their assumptions and an Excel check file |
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

Phases 1 to 5 of 6 done (data, stock selection, backtest, performance measures, final notebook). The Streamlit app comes next.
