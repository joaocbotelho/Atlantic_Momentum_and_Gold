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
            "Sentences generated from the numbers above (strategy vs PSI, "
            "without dividends). A starting point for the prospectus text."
        ),
        new_code_cell(
            "for line in metrics.interpret(table):\n"
            "    print('-', line, '\\n')"
        ),
        new_markdown_cell("## 5. Drawdowns: how far below the previous peak"),
        new_code_cell(
            "plots.drawdown_chart(result)\n"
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


NOTEBOOKS = {
    "F1_data_check.ipynb": data_check_notebook,
    "F2_stock_selection.ipynb": selection_notebook,
    "F3_backtest.ipynb": backtest_notebook,
    "F4_metrics.ipynb": metrics_notebook,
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
