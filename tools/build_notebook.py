"""Build the Colab notebooks from the engine code in psi_top5/.

Why: the notebook must run in a fresh Colab with nothing else, and the grader
should see all the code. So the notebook carries an exact copy of every
engine file, written to disk by `%%writefile` cells and then imported. The
app and the tests import the same files, so the numbers cannot diverge.

Never edit the .ipynb by hand: change the engine or the text below, then run
    python tools/build_notebook.py
tests/test_notebooks.py fails if a notebook is out of date.
"""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "psi_top5"
OUT_DIR = ROOT / "notebooks"

ENGINE_FILES_PHASE1 = ["__init__.py", "config.py", "constituents.py", "data.py", "strategy.py"]
ENGINE_FILES_PHASE2 = ENGINE_FILES_PHASE1
ENGINE_FILES_PHASE3 = ENGINE_FILES_PHASE2 + ["backtest.py", "plots.py"]
ENGINE_FILES_PHASE4 = ENGINE_FILES_PHASE3 + ["metrics.py"]
ENGINE_FILES_FINAL = ENGINE_FILES_PHASE4 + ["sensitivity.py"]

SETUP_CODE = """\
# Setup: install the Yahoo Finance library (Colab already has pandas, numpy,
# matplotlib, requests) and create the folder for the engine code.
!pip install -q --upgrade yfinance
import os
os.makedirs("psi_top5", exist_ok=True)"""


def module_cell(filename: str):
    code = (ENGINE / filename).read_text(encoding="utf-8")
    return new_code_cell(f"%%writefile psi_top5/{filename}\n{code}")


def engine_cells(files):
    cells = [new_markdown_cell(
        "## Engine code\n\n"
        "The next cells write the project's Python files to disk and are "
        "identical to the files in the GitHub repository (folder `psi_top5/`). "
        "They only define functions; nothing runs yet. Do not edit them here."
    )]
    cells += [module_cell(f) for f in files]
    return cells


# ---------------------------------------------------------------------------
# Phase 1: data check
# ---------------------------------------------------------------------------

def data_check_notebook():
    cells = [
        new_markdown_cell(
            "# PSI top 5: data check (phase 1)\n\n"
            "This notebook downloads every price the backtest needs and checks "
            "it. It does not run the strategy yet.\n\n"
            "**How to run:** in Google Colab, *Runtime > Run all*. It takes "
            "about one minute. Then *File > Download > Download .ipynb* and "
            "send the file back, so the outputs can be reviewed.\n\n"
            "Data sources: Yahoo Finance via `yfinance` (daily prices) and the "
            "ECB data API (3-month Euribor, monthly). Period: Dec 2014 to "
            "30 Oct 2026. No data files are used."
        ),
        new_code_cell(SETUP_CODE),
        *engine_cells(ENGINE_FILES_PHASE1),
        new_markdown_cell("## 1. Settings"),
        new_code_cell(
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import yfinance as yf\n"
            "from psi_top5 import constituents, data\n"
            "from psi_top5.config import Settings\n\n"
            "pd.set_option('display.width', 200)\n"
            "pd.set_option('display.max_columns', 20)\n"
            "pd.set_option('display.max_rows', 300)\n\n"
            "settings = Settings()\n"
            "settings.validate()\n"
            "print(settings)\n"
            "print('Download from', settings.data_start, 'to', settings.end_date)\n"
            "print('yfinance version:', yf.__version__, '| pandas version:', pd.__version__)"
        ),
        new_markdown_cell(
            "## 1b. Which Yahoo ticker has the PSI index?\n\n"
            "Yahoo has changed the PSI ticker before (`^PSI20` no longer "
            "works). This cell tries the known candidates and shows how much "
            "history each has. The code uses the first one with data."
        ),
        new_code_cell(
            "import logging\n"
            "logging.getLogger('yfinance').setLevel(logging.CRITICAL)\n"
            "rows = []\n"
            "for t in ['PSI20.LS', '^PSI20', 'PSI.LS', '^PSI', 'PSI20.NX']:\n"
            "    h = yf.download(t, start=settings.data_start, end=data._end_exclusive(settings.end_date),\n"
            "                    auto_adjust=False, progress=False)\n"
            "    c = h['Close'].squeeze() if len(h) else pd.Series(dtype=float)\n"
            "    c = c.dropna() if isinstance(c, pd.Series) else pd.Series(dtype=float)\n"
            "    rows.append({'ticker': t, 'prices': len(c),\n"
            "                 'first': c.index[0].date() if len(c) else None,\n"
            "                 'last': c.index[-1].date() if len(c) else None,\n"
            "                 'last_value': round(float(c.iloc[-1]), 2) if len(c) else None})\n"
            "pd.DataFrame(rows)"
        ),
        new_markdown_cell(
            "## 2. Download everything\n\n"
            "A few companies no longer exist on Yahoo (delisted after a "
            "takeover). They are listed in section 4."
        ),
        new_code_cell(
            "md = data.load_market_data(settings)\n"
            "print('Lisbon trading days:', len(md.close), "
            "'from', md.close.index[0].date(), 'to', md.close.index[-1].date())\n"
            "print('Stocks downloaded:', md.close.shape[1])\n"
            "print('Risk-free source:', md.rf_source, '| months:', len(md.rf_monthly))\n"
            "print('PSI index ticker used:', md.benchmark_ticker)"
        ),
        new_markdown_cell(
            "## 3. Quality of each price series\n\n"
            "`status` is `ok`, `no data`, or `check:` followed by the reason "
            "(daily moves above 40%, many missing days, prices that stop "
            "before the end date). A `check` is not necessarily an error: a "
            "takeover or a stock split can explain it. Each one is reviewed "
            "before phase 2."
        ),
        new_code_cell(
            "calendar = md.close.index\n"
            "q_stocks = data.quality_report(md.raw_close, calendar, settings.end_date)\n"
            "q_other = data.quality_report(md.raw_other, calendar, settings.end_date)\n"
            "pd.concat([q_other, q_stocks])"
        ),
        new_markdown_cell(
            "## 4. Which PSI members can be ranked each year\n\n"
            "A member can be ranked in year *t* only if it has a price on the "
            "last trading day of *t-2* and of *t-1*. `signal_return` is the "
            "price-only return of year *t-1* that will rank it in phase 2."
        ),
        new_code_cell(
            "coverage = data.coverage_by_year(md.close, settings)\n"
            "data.coverage_summary(coverage)"
        ),
        new_code_cell(
            "coverage.pivot(index='name', columns='year', values='status')"
            ".fillna('')"
        ),
        new_code_cell(
            "(coverage.pivot(index='name', columns='year', values='signal_return')"
            " * 100).round(1)"
        ),
        new_markdown_cell(
            "## 5. Gold in euros: cross-check\n\n"
            "We hold gold through Xetra-Gold (`4GLD.DE`, in euros). As a check, "
            "its yearly returns should be close to those of the US gold ETF "
            "`GLD` converted into euros with the `EURUSD=X` exchange rate. "
            "Differences of a few tenths of a point are normal (fees, "
            "closing times)."
        ),
        new_code_cell(
            "check = yf.download(['GLD', 'EURUSD=X'], start=settings.data_start,\n"
            "                    end=data._end_exclusive(settings.end_date),\n"
            "                    auto_adjust=False, progress=False)['Close'].ffill()\n"
            "gld_eur = (check['GLD'] / check['EURUSD=X']).dropna()\n"
            "gold_xetra = md.raw_other[settings.gold_ticker].dropna()\n"
            "yearly = pd.DataFrame({\n"
            "    '4GLD.DE (EUR)': gold_xetra.groupby(gold_xetra.index.year).last().pct_change(),\n"
            "    'GLD in EUR': gld_eur.groupby(gld_eur.index.year).last().pct_change(),\n"
            "}).dropna() * 100\n"
            "yearly['difference'] = yearly.iloc[:, 0] - yearly.iloc[:, 1]\n"
            "yearly.round(2)"
        ),
        new_markdown_cell(
            "## 6. PSI index: yearly returns\n\n"
            "Compare a few of these with the PSI returns published by Euronext "
            "or the press (for example 2022 and 2023). This confirms that the "
            "Yahoo ticker used is the index we think it is."
        ),
        new_code_cell(
            "b = md.benchmark\n"
            "(b.groupby(b.index.year).last().pct_change().dropna() * 100).round(2)"
            ".to_frame('PSI price return %')"
        ),
        new_markdown_cell(
            "## 7. Risk-free rate\n\n"
            "3-month Euribor, average of each month, in % per year. It was "
            "negative from 2015 to 2022."
        ),
        new_code_cell(
            "rf_pct_year = md.rf_monthly * 12 * 100\n"
            "rf_pct_year.groupby(rf_pct_year.index.year).mean().round(3)"
            ".to_frame('average Euribor 3M, % per year')"
        ),
        new_markdown_cell("## 8. Picture: PSI and gold, both starting at 1"),
        new_code_cell(
            "fig, ax = plt.subplots(figsize=(9, 4))\n"
            "(md.benchmark / md.benchmark.iloc[0]).plot(ax=ax, label='PSI (price index)')\n"
            "(md.gold / md.gold.dropna().iloc[0]).plot(ax=ax, label='Gold, 4GLD.DE (EUR)')\n"
            "ax.set_ylabel('Value of 1 euro invested')\n"
            "ax.legend()\n"
            "plt.show()"
        ),
    ]
    return new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
    })


# ---------------------------------------------------------------------------
# Phase 2: which stocks are bought each year
# ---------------------------------------------------------------------------

def selection_notebook():
    cells = [
        new_markdown_cell(
            "# PSI top 5: the stocks bought each year (phase 2)\n\n"
            "Each January the rule ranks the PSI members by their price return "
            "in the previous calendar year and buys the best 5. This notebook "
            "shows every pick from 2016 to 2026 and the numbers behind it. It "
            "does not compute portfolio returns yet (phase 3).\n\n"
            "**How to run:** in Google Colab, *Runtime > Run all* (about one "
            "minute). Then *File > Download > Download .ipynb* and send the file "
            "back, or screenshots of sections 2 to 5."
        ),
        new_code_cell(SETUP_CODE),
        *engine_cells(ENGINE_FILES_PHASE2),
        new_markdown_cell("## 1. Settings and data"),
        new_code_cell(
            "import pandas as pd\n"
            "from psi_top5 import constituents, data, strategy\n"
            "from psi_top5.config import Settings\n\n"
            "pd.set_option('display.width', 200)\n"
            "pd.set_option('display.max_columns', 20)\n"
            "pd.set_option('display.max_rows', 300)\n"
            "pd.set_option('display.max_colwidth', None)\n\n"
            "settings = Settings()\n"
            "md = data.load_market_data(settings)\n"
            "print(settings)\n"
            "print('PSI index ticker used:', md.benchmark_ticker)"
        ),
        new_markdown_cell(
            "## 2. The 5 stocks bought each January\n\n"
            "Best first. Trades happen at the close of the first trading day "
            "of each year."
        ),
        new_code_cell(
            "selection = strategy.selection_table(md.close, settings)\n"
            "strategy.picks_by_year(selection)"
        ),
        new_markdown_cell(
            "## 3. Detail: return that put each stock in the portfolio\n\n"
            "`return_previous_year` is the price return (no dividends) over the "
            "calendar year before the purchase, in %. `candidates_ranked` is how "
            "many PSI members had enough data to be ranked that year."
        ),
        new_code_cell(
            "show = selection.copy()\n"
            "show['return_previous_year'] = (show['return_previous_year'] * 100).round(1)\n"
            "show"
        ),
        new_markdown_cell(
            "## 4. Full ranking for two years, to check by hand\n\n"
            "For 2019 (ranked on 2018 returns) and 2023 (ranked on 2022 "
            "returns), every PSI member with the two prices used. Compare a "
            "few prices with the Euronext website (closing price on those two "
            "dates). Note: Yahoo prices are adjusted for stock splits; if a "
            "company split its shares later, Euronext will show a different "
            "price level but the same return."
        ),
        new_code_cell(
            "for year in (2019, 2023):\n"
            "    r = strategy.momentum_ranking(md.close, year)\n"
            "    r['signal_return'] = (r['signal_return'] * 100).round(2)\n"
            "    r[['price_start', 'price_end']] = r[['price_start', 'price_end']].round(4)\n"
            "    print(f'Ranking used in January {year}')\n"
            "    display(r)"
        ),
        new_markdown_cell(
            "## 5. How often each company was bought\n\n"
            "Useful for the concentration discussion in the prospectus."
        ),
        new_code_cell(
            "selection.groupby('name')['year'].agg(times_bought='count', "
            "years=lambda y: ', '.join(map(str, sorted(y))))"
            ".sort_values('times_bought', ascending=False)"
        ),
    ]
    return new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
    })


# ---------------------------------------------------------------------------
# Phase 3: the backtest
# ---------------------------------------------------------------------------

def backtest_notebook():
    cells = [
        new_markdown_cell(
            "# PSI top 5: backtest against the PSI (phase 3)\n\n"
            "Simulates 1 euro invested with the rule from the first trading "
            "day of 2016 to 30 Oct 2026: each January, 17% in each of the 5 "
            "PSI stocks with the highest price return in the previous year and "
            "15% in gold (Xetra-Gold, EUR); 0.20% transaction cost on every "
            "euro traded; positions drift with prices between rebalances.\n\n"
            "**How to run:** in Google Colab, *Runtime > Run all* (about one "
            "minute). Send screenshots of sections 2 to 6."
        ),
        new_code_cell(SETUP_CODE),
        *engine_cells(ENGINE_FILES_PHASE3),
        new_markdown_cell("## 1. Settings and data"),
        new_code_cell(
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from psi_top5 import backtest, data, plots\n"
            "from psi_top5.config import Settings\n\n"
            "pd.set_option('display.width', 200)\n"
            "pd.set_option('display.max_colwidth', None)\n\n"
            "settings = Settings()\n"
            "md = data.load_market_data(settings)\n"
            "print(settings)\n"
            "print('PSI index ticker used:', md.benchmark_ticker)"
        ),
        new_markdown_cell(
            "## 2. Run the backtest\n\n"
            "Main version: prices without dividends on both sides, a fair "
            "comparison with the PSI price index (decision D4). Extra version: "
            "the same stocks, with dividends reinvested."
        ),
        new_code_cell(
            "result = backtest.run_backtest(md, settings)\n"
            "result_div = backtest.run_backtest(md, settings, with_dividends=True)\n"
            "print('First day:', result.value.index[0].date(), '| last day:', result.value.index[-1].date())\n"
            "print(f'Final value of 1 euro: strategy {result.value.iloc[-1]:.3f}, '\n"
            "      f'strategy with dividends {result_div.value.iloc[-1]:.3f}, PSI {result.benchmark.iloc[-1]:.3f}')"
        ),
        new_markdown_cell("## 3. Cumulative value, both starting at 1"),
        new_code_cell(
            "plots.cumulative_chart(result, with_dividends=result_div)\n"
            "plt.show()"
        ),
        new_markdown_cell(
            "## 4. Return in each calendar year, %\n\n"
            "2016 starts on 4 Jan and 2026 ends on 30 Oct (partial years)."
        ),
        new_code_cell(
            "yearly = result.yearly_returns()\n"
            "yearly['strategy with dividends'] = result_div.yearly_returns()['strategy']\n"
            "yearly['strategy minus PSI'] = yearly['strategy'] - yearly['PSI']\n"
            "display((yearly * 100).round(1))\n"
            "plots.yearly_bar_chart(result.yearly_returns())\n"
            "plt.show()"
        ),
        new_markdown_cell(
            "## 5. What happened at each January rebalance\n\n"
            "`turnover`: sum of all purchases and sales as a share of the "
            "portfolio. The first purchase is 100%; replacing all 5 stocks is "
            "170% (85% sold plus 85% bought). `cost_pct_of_portfolio`: "
            "transaction cost paid that day (0.20% x turnover)."
        ),
        new_code_cell(
            "reb = result.rebalances.copy()\n"
            "reb['turnover'] = (reb['turnover'] * 100).round(1)\n"
            "reb['cost_pct_of_portfolio'] = (reb['cost_pct_of_portfolio'] * 100).round(3)\n"
            "display(reb[['trade_date', 'turnover', 'cost_pct_of_portfolio', 'stocks_bought']])\n"
            "print('Average turnover per rebalance (excluding the first purchase): '\n"
            "      f\"{result.rebalances['turnover'].iloc[1:].mean():.0%}\")\n"
            "print('Stocks that stopped trading while held:', 'none' if result.events.empty else '')\n"
            "if not result.events.empty:\n"
            "    display(result.events)"
        ),
        new_markdown_cell(
            "## 6. Consistency checks\n\n"
            "Each line must say `True`. They confirm the engine's bookkeeping "
            "on the real data."
        ),
        new_code_cell(
            "w = result.weights\n"
            "checks = {\n"
            "    'both series start at 1 on the same day':\n"
            "        result.value.iloc[0] == 1 and result.benchmark.iloc[0] == 1\n"
            "        and result.value.index[0] == result.benchmark.index[0],\n"
            "    'weights add up to 100% every day': bool(((w.sum(axis=1) - 1).abs() < 1e-9).all()),\n"
            "    'no day without a portfolio value': bool(result.value.notna().all()),\n"
            "    'product of yearly returns = final value':\n"
            "        abs((1 + result.yearly_returns()['strategy']).prod() - result.value.iloc[-1]) < 1e-9,\n"
            "    'dividend version holds the same stocks':\n"
            "        list(result.rebalances['stocks_bought']) == list(result_div.rebalances['stocks_bought']),\n"
            "    'gold is 15% right after each rebalance': bool(all(\n"
            "        abs(w['GOLD'].loc[w.index > pd.Timestamp(d)].iloc[0] - settings.gold_weight) < 0.01\n"
            "        for d in result.rebalances['trade_date'])),\n"
            "}\n"
            "pd.Series(checks, name='ok')"
        ),
    ]
    return new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
    })


# ---------------------------------------------------------------------------
# Phase 4: performance measures
# ---------------------------------------------------------------------------

def metrics_notebook():
    cells = [
        new_markdown_cell(
            "# PSI top 5: performance measures (phase 4)\n\n"
            "The measures the assignment asks for (average annual return, "
            "volatility, Sharpe ratio, alpha, information ratio and beta), "
            "how they are computed, and what each one means for a client. "
            "It also writes an Excel file that recomputes the main measures "
            "with Excel formulas, so the numbers can be checked by hand.\n\n"
            "**How to run:** in Google Colab, *Runtime > Run all* (about one "
            "minute). The Excel file downloads at the end. Send screenshots of "
            "sections 2 to 5 and the Excel file."
        ),
        new_code_cell(SETUP_CODE),
        *engine_cells(ENGINE_FILES_PHASE4),
        new_markdown_cell("## 1. Settings, data and backtest"),
        new_code_cell(
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from psi_top5 import backtest, data, metrics, plots\n"
            "from psi_top5.config import Settings\n\n"
            "pd.set_option('display.width', 200)\n"
            "pd.set_option('display.max_colwidth', None)\n\n"
            "settings = Settings()\n"
            "md = data.load_market_data(settings)\n"
            "result = backtest.run_backtest(md, settings)\n"
            "result_div = backtest.run_backtest(md, settings, with_dividends=True)\n"
            "print(settings)\n"
            "print('Period:', result.value.index[0].date(), 'to', result.value.index[-1].date(),\n"
            "      '| risk-free source:', md.rf_source)"
        ),
        new_markdown_cell(
            "## 2. Performance table\n\n"
            "Main comparison: strategy and PSI, both without dividends. The "
            "middle column shows the same strategy with dividends reinvested "
            "(its alpha and information ratio are flattered, because the PSI "
            "column has no dividends)."
        ),
        new_code_cell(
            "table = metrics.performance_table(result, md.rf_monthly, result_with_dividends=result_div)\n"
            "metrics.format_table(table)"
        ),
        new_markdown_cell("## 3. How the measures are computed"),
        new_code_cell(
            "for line in metrics.ASSUMPTIONS:\n"
            "    print('-', line)"
        ),
        new_markdown_cell(
            "## 4. What each measure means for the client\n\n"
            "Sentences generated from the numbers above (strategy vs benchmark, "
            "without dividends). A starting point for the prospectus text."
        ),
        new_code_cell(
            "for line in metrics.interpret(table):\n"
            "    print('-', line, '\\n')"
        ),
        new_markdown_cell("## 5. Drawdowns: how far below the previous peak"),
        new_code_cell(
            "plots.drawdown_chart(result, with_dividends=result_div)\n"
            "plt.show()"
        ),
        new_markdown_cell(
            "## 6. Excel file to check the numbers\n\n"
            "Sheet *Monthly returns* has the monthly returns; sheet *Check* "
            "recomputes the measures with Excel formulas (AVERAGE, STDEV, "
            "SLOPE, INTERCEPT) next to the Python value. The *Difference* "
            "column should be zero (up to rounding)."
        ),
        new_code_cell(
            "path = metrics.export_check_workbook(result, md.rf_monthly, 'PSI_top5_check.xlsx')\n"
            "try:\n"
            "    from google.colab import files\n"
            "    files.download(path)\n"
            "except ImportError:\n"
            "    print('Saved', path)"
        ),
    ]
    return new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
    })


# ---------------------------------------------------------------------------
# Phase 5: the notebook handed in with the prospectus
# ---------------------------------------------------------------------------

FINAL_INTRO = """\
# Atlantic Momentum & Gold (PSI top 5 momentum with gold): backtest notebook

**Course:** 2270 Financial Modeling, Nova SBE, Fall 2026
**Moodle group:** Group B
**Members:** José Diogo Moura (62560), Pedro Santos Lima (80096), João Correia Botelho (79368),
Benedita Rola Pereira (62601), Joana Machado (62597), Domingos Fezas Vital (56938)
**App (Streamlit):** https://atlantic-momentum-gold.streamlit.app
**Code (GitHub):** https://github.com/joaocbotelho/Atlantic_Momentum_and_Gold

This notebook reproduces every number and chart in the prospectus. It runs
from top to bottom in a fresh Google Colab session, downloads all data from
public APIs and uses no data files.

**The strategy in one paragraph.** On the first trading day of each January,
the portfolio buys the 5 stocks of the PSI (the main Lisbon stock index) that
had the highest price return in the previous calendar year, 17% each, and puts
the remaining 15% in physical gold held through Xetra-Gold (euro-denominated).
Nothing is traded during the year; the next January the portfolio is rebuilt
from scratch with the new top 5 and gold goes back to 15%.

| | |
|---|---|
| Backtest period | first trading day of 2016 (4 Jan 2016) to **30 Oct 2026** |
| Data frequency | daily prices; performance measures on monthly returns |
| Main comparison | strategy with dividends reinvested vs PSI All-Share Gross Return index (`^BVLG`) |
| Second comparison | strategy price only vs PSI price index |
| Transaction cost | 0.20% of every euro bought or sold (our estimate) |
| Data | Yahoo Finance (`yfinance`): stocks, gold, indices. ECB data API: 3-month Euribor |

**How to run:** *Runtime > Run all*. It needs an internet connection and takes
about two minutes. Nothing else needs to be installed or uploaded.

**Contents:** 1 settings · 2 investment universe · 3 data and checks ·
4 stocks bought each year · 5 backtest · 6 performance measures ·
7 drawdowns · 8 sensitivity · 9 consistency checks · 10 implementation,
risks and limitations · 11 data sources · 12 use of AI
"""

LIMITATIONS = """\
## 10. Implementation, risks and limitations

**Implementation.** The portfolio has six positions, all traded in euros: five
shares on Euronext Lisbon and Xetra-Gold (`4GLD.DE`) on Xetra. An investor needs
a broker with access to both markets. Orders are placed once a year, at the
close of the first trading day of January, so the strategy takes little time to
run. The ranking only needs the closing prices of 31 December, which are known
before the trade.

**Rebalancing.** Once a year. Between Januaries the weights drift with prices:
a stock that doubles can reach about a third of the portfolio. More frequent
rebalancing would keep the weights closer to target but would cost more in
trading; the momentum signal itself is defined on a calendar year.

**Transaction costs.** We charge 0.20% of every euro bought or sold, our
estimate of brokerage fees plus the bid-ask spread for a retail investor in
large Lisbon stocks. Turnover is high (section 5), because the top 5 usually
changes a lot from one year to the next, so costs matter. Section 8 shows the
results with 0% and 0.50%. Taxes on gains and dividends are not modelled.

**Risks for the client.**
* *Concentration.* Five stocks from one small market. One stock can drive a
  whole year (for example a stock that rose several times over in a single
  year), and some sectors (energy, utilities, banks) dominate the PSI.
* *Momentum crashes.* Last year's winners can fall sharply when the market
  turns, and the portfolio only reacts the following January.
* *Liquidity.* Some PSI members trade little; large orders would move prices.
* *Gold.* Gold is volatile and pays no income. It is there to soften equity
  falls, which it does not do every year.
* *No currency risk:* every asset is priced in euros.

**Limitations of the backtest.**
* *Look-ahead bias is avoided by construction:* the stocks for year *t* are
  ranked with prices up to 31 December of *t-1* only, the universe is the PSI
  composition at that date, and every portfolio value on day *d* uses prices
  of day *d* or earlier. Section 9 checks this on the real data: hiding all
  prices after each trade date does not change any pick.
* *Survivorship bias is reduced but not removed:* we use the historical PSI
  composition of each year (section 2), not today's members. But Yahoo no
  longer has prices for some former members that were taken over (section 3).
  They cannot be ranked, so in those years the choice is made among fewer
  stocks.
* *Index composition:* the yearly member lists were rebuilt from public
  sources (section 2), with medium confidence for most years.
* *Benchmark with dividends:* the PSI Gross Return index is not available
  on Yahoo, so the main comparison uses the PSI All-Share Gross Return index
  (`^BVLG`). It includes the PSI companies but also other Lisbon shares, so in
  some years it moves differently from the PSI (section 3d), while the
  strategy only buys PSI stocks.
* *Data quality:* Yahoo prices adjusted for dividends depend on Yahoo's
  dividend records, which we cannot fully verify.
* *Short history:* 11 yearly decisions are few to separate skill from luck;
  the alpha p-value in section 6 says how far the evidence goes.
* Past performance does not guarantee future results.
"""

SOURCES_TEXT = """\
## 11. Data sources and references

* Yahoo Finance through the `yfinance` Python library: daily closing prices
  of the PSI members (field `Close`, adjusted for splits; field `Adj Close`,
  also adjusted for dividends), Xetra-Gold `4GLD.DE`, PSI index `PSI20.LS`,
  PSI All-Share Gross Return index `^BVLG`.
* European Central Bank data API, series `FM.M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA`
  (3-month Euribor, monthly average). Backup: FRED series `IR3TIB01EZM156N`.
* PSI composition by year: see the sources printed in section 2.
"""

AI_TEXT = """\
## 12. Use of AI

* **Tool:** Claude Code (Anthropic). No other AI tool was used.
* **Purpose:** writing and testing the Python code of this notebook, the
  engine files and the Streamlit app; reconstructing the year-by-year PSI
  composition from public sources (Euronext index review notices); structuring
  and editing the text of the prospectus. The strategy was conceived and chosen
  by the group (universe, selection rule, weights, gold, rebalancing, costs,
  benchmark, period); AI was not used to generate it. An early AI-assisted
  comparison of generic strategy options was read during the group's
  discussion but not adopted.
* **How we verified it:** we ran every step in Colab and checked the outputs:
  the PSI yearly returns against those published by Euronext; Xetra-Gold
  against the US gold ETF converted into euros; individual prices and picks
  against public sources (e.g. Teixeira Duarte in 2025); the PSI members of
  each year against Euronext notices and Yahoo tickers; the performance
  measures against an Excel file that recomputes them with Excel formulas;
  and automated tests (in the GitHub repository) that compare the engine with
  results worked out by hand. The group is responsible for the code, the
  strategy and the conclusions.
"""


def final_notebook():
    cells = [
        new_markdown_cell(FINAL_INTRO),
        new_code_cell(SETUP_CODE),
        *engine_cells(ENGINE_FILES_FINAL),
        new_markdown_cell(
            "## 1. Settings\n\n"
            "Every assumption lives in `psi_top5/config.py` (class `Settings`). "
            "Change it there, or create `Settings(...)` with other values, to "
            "rerun everything with different assumptions."
        ),
        new_code_cell(
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import yfinance as yf\n"
            "from psi_top5 import backtest, constituents, data, metrics, plots, sensitivity, strategy\n"
            "from psi_top5.config import Settings\n\n"
            "pd.set_option('display.width', 200)\n"
            "pd.set_option('display.max_columns', 20)\n"
            "pd.set_option('display.max_rows', 300)\n"
            "pd.set_option('display.max_colwidth', None)\n\n"
            "settings = Settings()\n"
            "settings.validate()\n"
            "pd.Series({\n"
            "    'First rebalance': f'first trading day of {settings.start_year}',\n"
            "    'End date (last day included)': settings.end_date,\n"
            "    'Prices downloaded from': settings.data_start,\n"
            "    'Stocks bought each January': settings.n_stocks,\n"
            "    'Weight of each stock after rebalancing': f'{settings.stock_weight:.0%}',\n"
            "    'Gold weight after rebalancing': f'{settings.gold_weight:.0%} ({settings.gold_ticker})',\n"
            "    'Transaction cost per euro traded': f'{settings.transaction_cost:.2%}',\n"
            "    'Benchmark, with dividends': settings.benchmark_tr_ticker,\n"
            "    'Benchmark, price only': settings.benchmark_ticker,\n"
            "    'yfinance / pandas versions': f'{yf.__version__} / {pd.__version__}',\n"
            "}, name='value').to_frame()"
        ),
        new_markdown_cell(
            "## 2. Investment universe: PSI members each January\n\n"
            "Each year the strategy can only buy the companies that were in the "
            "PSI at the start of that year (not today's members), to limit "
            "survivorship bias. The lists are written in `constituents.py` with "
            "their sources."
        ),
        new_code_cell(
            "universe = pd.DataFrame([\n"
            "    {'year': y, 'members': len(constituents.members(y)),\n"
            "     'companies': ', '.join(constituents.name(t) for t in constituents.members(y)),\n"
            "     'source': constituents.SOURCES[y][0], 'confidence': constituents.SOURCES[y][1]}\n"
            "    for y in constituents.CONSTITUENTS]).set_index('year')\n"
            "universe"
        ),
        new_markdown_cell(
            "## 3. Data and checks\n\n"
            "Download everything (about one minute). Some former PSI members no "
            "longer exist on Yahoo; they are listed below."
        ),
        new_code_cell(
            "md = data.load_market_data(settings)\n"
            "print('Lisbon trading days:', len(md.close), 'from', md.close.index[0].date(),\n"
            "      'to', md.close.index[-1].date())\n"
            "print('PSI price index ticker:', md.benchmark_ticker)\n"
            "print('Total return index ticker:', md.benchmark_tr_ticker or 'NOT AVAILABLE')\n"
            "print('Risk-free rate source:', md.rf_source)\n"
            "for note in md.notes:\n"
            "    print('NOTE:', note)"
        ),
        new_markdown_cell(
            "### 3a. Companies without prices on Yahoo, and the years they were in the PSI\n\n"
            "These cannot be ranked in those years (survivorship limitation, section 10)."
        ),
        new_code_cell(
            "missing = [t for t in md.raw_close.columns if md.raw_close[t].dropna().empty]\n"
            "pd.DataFrame([{'ticker': t, 'name': constituents.name(t),\n"
            "               'PSI member in': ', '.join(str(y) for y in constituents.CONSTITUENTS\n"
            "                                          if t in constituents.members(y))}\n"
            "              for t in missing])"
        ),
        new_markdown_cell(
            "### 3b. Price series that need a second look\n\n"
            "Series with daily moves above 40%, many missing days or prices that "
            "stop early. A flag is not necessarily an error (a takeover or a "
            "real crash can explain it); each one was reviewed."
        ),
        new_code_cell(
            "calendar = md.close.index\n"
            "q = pd.concat([data.quality_report(md.raw_other, calendar, settings.end_date),\n"
            "               data.quality_report(md.raw_close, calendar, settings.end_date)])\n"
            "print(f\"{(q['status'] == 'ok').sum()} series ok, {(q['status'] == 'no data').sum()} without data\")\n"
            "q[q['status'].str.startswith('check')]"
        ),
        new_markdown_cell("### 3c. PSI members that can be ranked each year"),
        new_code_cell(
            "data.coverage_summary(data.coverage_by_year(md.close, settings))"
        ),
        new_markdown_cell(
            "### 3d. The two benchmarks, year by year\n\n"
            "Calendar-year returns of the PSI price index and of the PSI All-Share "
            "Gross Return index (dividends reinvested), both from Yahoo. The "
            "All-Share is a broader basket than the PSI, so the gap between the two "
            "is not only dividends."
        ),
        new_code_cell(
            "def yearly(s):\n"
            "    s = s.dropna()\n"
            "    return s.groupby(s.index.year).last().pct_change() * 100\n\n"
            "idx = pd.DataFrame({'PSI price (PSI20.LS)': yearly(md.benchmark)})\n"
            "if md.benchmark_tr is not None:\n"
            "    idx['PSI All-Share GR (^BVLG)'] = yearly(md.benchmark_tr)\n"
            "idx.loc[settings.start_year + 1:].round(2)"
        ),
        new_markdown_cell(
            "### 3e. Gold in euros: cross-check\n\n"
            "Xetra-Gold against the US gold ETF `GLD` converted into euros. "
            "Small yearly differences are normal (fees, closing times)."
        ),
        new_code_cell(
            "chk = yf.download(['GLD', 'EURUSD=X'], start=settings.data_start,\n"
            "                  end=data._end_exclusive(settings.end_date),\n"
            "                  auto_adjust=False, progress=False)['Close'].ffill()\n"
            "gold_check = pd.DataFrame({'4GLD.DE (EUR)': yearly(md.raw_other[settings.gold_ticker]),\n"
            "                           'GLD in EUR': yearly(chk['GLD'] / chk['EURUSD=X'])}).dropna()\n"
            "gold_check['difference'] = gold_check.iloc[:, 0] - gold_check.iloc[:, 1]\n"
            "gold_check.round(2)"
        ),
        new_markdown_cell(
            "## 4. The 5 stocks bought each January\n\n"
            "Best first, ranked on the price return of the previous calendar "
            "year (dividends do not affect the choice)."
        ),
        new_code_cell(
            "selection = strategy.selection_table(md.close, settings)\n"
            "strategy.picks_by_year(selection)"
        ),
        new_code_cell(
            "show = selection[['year', 'position', 'name', 'return_previous_year', 'candidates_ranked']].copy()\n"
            "show['return_previous_year'] = (show['return_previous_year'] * 100).round(1)\n"
            "show.rename(columns={'return_previous_year': 'return previous year, %'})"
        ),
        new_code_cell(
            "print('How often each company was bought (concentration):')\n"
            "selection.groupby('name')['year'].agg(times_bought='count',\n"
            "    years=lambda y: ', '.join(map(str, sorted(y)))).sort_values('times_bought', ascending=False)"
        ),
        new_markdown_cell(
            "## 5. Backtest\n\n"
            "1 euro invested at the close of the first trading day of "
            "%d. Main view: strategy with dividends reinvested against the PSI "
            "All-Share Gross Return index (solid lines). Second view: both "
            "without dividends (dashed lines). The two strategy lines hold "
            "exactly the same stocks." % 2016
        ),
        new_code_cell(
            "result_div = backtest.run_backtest(md, settings, with_dividends=True)   # main view\n"
            "result = backtest.run_backtest(md, settings)                           # price only\n"
            "print('Main benchmark:', result_div.benchmark_label)\n"
            "print('Period:', result.value.index[0].date(), 'to', result.value.index[-1].date())\n"
            "plots.cumulative_chart(result, with_dividends=result_div)\n"
            "plt.show()"
        ),
        new_markdown_cell(
            "### 5a. Return in each calendar year, %\n\n"
            "2016 starts on 4 Jan and 2026 ends on 30 Oct (partial years)."
        ),
        new_code_cell(
            "y_div, y_px = result_div.yearly_returns(), result.yearly_returns()\n"
            "yearly_table = pd.DataFrame({\n"
            "    'Strategy with dividends': y_div['strategy'],\n"
            "    'Benchmark with dividends': y_div['PSI'],\n"
            "    'Difference': y_div['strategy'] - y_div['PSI'],\n"
            "    'Strategy price only': y_px['strategy'],\n"
            "    'PSI price only': y_px['PSI'],\n"
            "}) * 100\n"
            "print(f\"Strategy with dividends beat its benchmark in {(yearly_table['Difference'] > 0).sum()} \"\n"
            "      f\"of {len(yearly_table)} years.\")\n"
            "display(yearly_table.round(1))\n"
            "plots.yearly_bar_chart(y_div, bench_label='PSI All-Share GR')\n"
            "plt.show()"
        ),
        new_markdown_cell(
            "### 5b. Each January rebalance: turnover and costs\n\n"
            "`turnover`: purchases plus sales as a share of the portfolio. The "
            "first purchase is 100%; replacing all 5 stocks is about 170%."
        ),
        new_code_cell(
            "reb = result_div.rebalances.copy()\n"
            "reb['turnover'] = (reb['turnover'] * 100).round(1)\n"
            "reb['cost_pct_of_portfolio'] = (reb['cost_pct_of_portfolio'] * 100).round(3)\n"
            "display(reb[['trade_date', 'turnover', 'cost_pct_of_portfolio', 'stocks_bought']])\n"
            "print('Average turnover per rebalance, excluding the first purchase: '\n"
            "      f\"{result_div.rebalances['turnover'].iloc[1:].mean():.0%}\")\n"
            "print('Stocks that stopped trading while held:', 'none' if result_div.events.empty else '')\n"
            "if not result_div.events.empty:\n"
            "    display(result_div.events)"
        ),
        new_markdown_cell(
            "## 6. Performance measures\n\n"
            "Two like-for-like pairs. Each strategy's beta, alpha, tracking "
            "error and information ratio are measured against the benchmark "
            "next to it. Beta is not annualised."
        ),
        new_code_cell(
            "table = metrics.performance_table(result, md.rf_monthly, result_with_dividends=result_div)\n"
            "metrics.format_table(table)"
        ),
        new_markdown_cell("### 6a. How the measures are computed"),
        new_code_cell(
            "for line in metrics.ASSUMPTIONS:\n"
            "    print('-', line)"
        ),
        new_markdown_cell(
            "### 6b. What each measure means for the client (main view)\n\n"
            "Generated from the numbers above."
        ),
        new_code_cell(
            "for line in metrics.interpret(table):\n"
            "    print('-', line, '\\n')"
        ),
        new_markdown_cell(
            "## 7. Drawdowns: how far below the previous peak\n\n"
            "The size of the falls a client would have lived through."
        ),
        new_code_cell(
            "plots.drawdown_chart(result, with_dividends=result_div)\n"
            "plt.show()"
        ),
        new_markdown_cell(
            "## 8. Sensitivity: change one assumption at a time\n\n"
            "Each row reruns the whole backtest with one setting changed and the "
            "others at the base case (main view, with dividends). A later start "
            "covers a shorter period, so it is compared with the benchmark over "
            "that same period."
        ),
        new_code_cell(
            "sens = sensitivity.sensitivity_table(md, settings)\n"
            "beat = (sens['CAGR minus benchmark'].astype(float) > 0).sum()\n"
            "print(f'The strategy grew faster than its benchmark in {beat} of {len(sens)} scenarios.')\n"
            "sensitivity.format_sensitivity(sens)"
        ),
        new_markdown_cell(
            "## 9. Consistency checks\n\n"
            "Each line must say `True`."
        ),
        new_code_cell(
            "w = result_div.weights\n"
            "years = strategy.rebalance_years(md.close.index, settings)\n"
            "no_lookahead = all(\n"
            "    strategy.select_stocks(md.close, y, settings.n_stocks)\n"
            "    == strategy.select_stocks(md.close.loc[:strategy.rebalance_date(md.close.index, y)], y, settings.n_stocks)\n"
            "    for y in years)\n"
            "checks = {\n"
            "    'all series start at 1 on the same day': all(\n"
            "        s.iloc[0] == 1 and s.index[0] == result.value.index[0]\n"
            "        for s in (result.value, result.benchmark, result_div.value, result_div.benchmark)),\n"
            "    'weights add up to 100% every day': bool(((w.sum(axis=1) - 1).abs() < 1e-9).all()),\n"
            "    'no day without a portfolio value': bool(result_div.value.notna().all() and result.value.notna().all()),\n"
            "    'product of yearly returns = final value': abs(\n"
            "        (1 + result_div.yearly_returns()['strategy']).prod() - result_div.value.iloc[-1]) < 1e-9,\n"
            "    'both versions hold the same stocks':\n"
            "        list(result.rebalances['stocks_bought']) == list(result_div.rebalances['stocks_bought']),\n"
            "    'picks are those of section 4': list(result_div.rebalances['stocks_bought']) == [\n"
            "        ', '.join(g.sort_values('position')['name']) for _, g in selection.groupby('year')],\n"
            "    'gold back to its weight after each rebalance': bool(all(\n"
            "        abs(w['GOLD'].loc[w.index > pd.Timestamp(d)].iloc[0] - settings.gold_weight) < 0.01\n"
            "        for d in result_div.rebalances['trade_date'])),\n"
            "    'no look-ahead: hiding later prices changes no pick': no_lookahead,\n"
            "    'sensitivity base case = main result': abs(\n"
            "        float(sens.loc['Base case', 'Final value of 1 euro']) - result_div.value.iloc[-1]) < 1e-12,\n"
            "    'main benchmark is the PSI All-Share GR': result_div.benchmark_label.startswith(backtest.TOTAL_RETURN_LABEL),\n"
            "}\n"
            "pd.Series(checks, name='ok')"
        ),
        new_markdown_cell(LIMITATIONS),
        new_markdown_cell(SOURCES_TEXT),
        new_markdown_cell(AI_TEXT),
        new_markdown_cell(
            "## Appendix: Excel file to check the measures by hand\n\n"
            "Recomputes the main view's measures with Excel formulas next to the "
            "Python values (column *Difference* should be zero). Optional: it "
            "downloads a file in Colab."
        ),
        new_code_cell(
            "path = metrics.export_check_workbook(result_div, md.rf_monthly, 'PSI_top5_check.xlsx')\n"
            "try:\n"
            "    from google.colab import files\n"
            "    files.download(path)\n"
            "except ImportError:\n"
            "    print('Saved', path)"
        ),
        new_markdown_cell(
            "## Appendix: figures and tables used in the prospectus\n\n"
            "Saves every figure and table that appears in the prospectus into "
            "`prospectus_files.zip` (PNG figures and one Excel file), so the "
            "prospectus uses exactly the numbers of this notebook. Optional: "
            "it downloads a file in Colab."
        ),
        new_code_cell(
            "import os, zipfile\n"
            "out = 'prospectus_files'\n"
            "os.makedirs(out, exist_ok=True)\n"
            "figures = {\n"
            "    'fig1_cumulative.png': lambda: plots.cumulative_chart(result, with_dividends=result_div),\n"
            "    'fig2_yearly.png': lambda: plots.yearly_bar_chart(y_div, bench_label='PSI All-Share GR'),\n"
            "    'fig3_drawdown.png': lambda: plots.drawdown_chart(result, with_dividends=result_div),\n"
            "}\n"
            "for name, draw in figures.items():\n"
            "    ax = draw()\n"
            "    ax.figure.savefig(os.path.join(out, name), dpi=220, bbox_inches='tight')\n"
            "    plt.close(ax.figure)\n"
            "picks = selection[selection['position'] <= settings.n_stocks]\n"
            "daily = pd.DataFrame({'Strategy with dividends': result_div.value,\n"
            "                      result_div.benchmark_label: result_div.benchmark,\n"
            "                      'Strategy price only': result.value,\n"
            "                      result.benchmark_label: result.benchmark})\n"
            "with pd.ExcelWriter(os.path.join(out, 'tables.xlsx')) as xl:\n"
            "    table.to_excel(xl, sheet_name='Measures (raw)')\n"
            "    metrics.format_table(table).to_excel(xl, sheet_name='Measures (shown)')\n"
            "    yearly_table.round(2).to_excel(xl, sheet_name='Yearly returns %')\n"
            "    picks.to_excel(xl, sheet_name='Stocks picked', index=False)\n"
            "    result_div.rebalances.to_excel(xl, sheet_name='Rebalances')\n"
            "    sens.to_excel(xl, sheet_name='Sensitivity')\n"
            "    metrics.monthly_table(result_div, md.rf_monthly).to_excel(xl, sheet_name='Monthly returns')\n"
            "    daily.to_excel(xl, sheet_name='Daily values of 1 euro')\n"
            "    pd.Series({'start': str(result.value.index[0].date()), 'end': str(result.value.index[-1].date()),\n"
            "               'risk-free source': md.rf_source, 'benchmark ticker': md.benchmark_ticker,\n"
            "               'notes': ' | '.join(md.notes)}, name='value').to_excel(xl, sheet_name='Run info')\n"
            "with zipfile.ZipFile('prospectus_files.zip', 'w') as z:\n"
            "    for f in sorted(os.listdir(out)):\n"
            "        z.write(os.path.join(out, f), f)\n"
            "try:\n"
            "    from google.colab import files\n"
            "    files.download('prospectus_files.zip')\n"
            "except ImportError:\n"
            "    print('Saved prospectus_files.zip:', sorted(os.listdir(out)))"
        ),
    ]
    return new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
    })


NOTEBOOKS = {
    "F1_data_check.ipynb": data_check_notebook,
    "F2_stock_selection.ipynb": selection_notebook,
    "F3_backtest.ipynb": backtest_notebook,
    "F4_metrics.ipynb": metrics_notebook,
    "PSI_top5_backtest.ipynb": final_notebook,
}


def build(name: str):
    return NOTEBOOKS[name]()


def main():
    OUT_DIR.mkdir(exist_ok=True)
    for name, make in NOTEBOOKS.items():
        nb = make()
        nbformat.validate(nb)
        nbformat.write(nb, OUT_DIR / name)
        print("wrote", OUT_DIR / name)


if __name__ == "__main__":
    main()
