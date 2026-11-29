"""Charts for the notebook and the prospectus.

Style: one accent colour for the strategy, grey for the benchmark, thin
lines, light grid, the end value written next to each line.
"""

import matplotlib.pyplot as plt
import pandas as pd

ACCENT = "#1f4e79"        # strategy
ACCENT_LIGHT = "#7fa7cc"  # strategy with dividends
BENCH = "#7f7f7f"         # PSI
GRID = "#e6e6e6"


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bfbfbf")
    ax.tick_params(colors="#404040", labelsize=9)


def cumulative_chart(result, with_dividends=None, title=None, ax=None):
    """Value of 1 euro invested in the strategy and in the PSI, both starting at 1.

    `result`: backtest.BacktestResult (prices without dividends).
    `with_dividends`: optional second BacktestResult (prices with dividends),
    drawn as a dashed line.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))
    lines = [(result.value, "Strategy (price only)", ACCENT, "-", 2.0),
             (result.benchmark, "PSI index (price only)", BENCH, "-", 1.6)]
    if with_dividends is not None:
        lines.insert(1, (with_dividends.value, "Strategy with dividends", ACCENT_LIGHT, "--", 1.6))

    for series, label, color, style, width in lines:
        ax.plot(series.index, series.values, color=color, linestyle=style,
                linewidth=width, label=label)
        ax.annotate(f"{series.iloc[-1]:.2f}", xy=(series.index[-1], series.iloc[-1]),
                    xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=9, color="#404040")

    ax.axhline(1.0, color="#bfbfbf", linewidth=0.8)
    ax.set_ylabel("Value of 1 euro invested", fontsize=9, color="#404040")
    start = result.value.index[0].strftime("%d %b %Y")
    end = result.value.index[-1].strftime("%d %b %Y")
    if title is None:
        title = (f"1 euro in the strategy became {result.value.iloc[-1]:.2f}; "
                 f"in the PSI, {result.benchmark.iloc[-1]:.2f}")
    ax.set_title(title, loc="left", fontsize=11, color="#202020")
    ax.text(0, -0.14, f"Daily values, {start} to {end}. Source: Yahoo Finance; own calculations.",
            transform=ax.transAxes, fontsize=8, color="#7f7f7f")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    return ax


def yearly_bar_chart(yearly: pd.DataFrame, ax=None):
    """Calendar-year returns of the strategy and the PSI, side by side, in %."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))
    years = yearly.index.astype(str)
    x = range(len(years))
    width = 0.38
    ax.bar([i - width / 2 for i in x], yearly["strategy"] * 100, width, color=ACCENT, label="Strategy")
    ax.bar([i + width / 2 for i in x], yearly["PSI"] * 100, width, color=BENCH, label="PSI")
    ax.axhline(0, color="#7f7f7f", linewidth=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(years)
    ax.set_ylabel("Return in the year, %", fontsize=9, color="#404040")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    return ax


def drawdown_chart(result, ax=None):
    """How far each series was below its previous peak, in %, every day."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 3.5))
    for series, label, color in ((result.value, "Strategy", ACCENT),
                                 (result.benchmark, "PSI", BENCH)):
        dd = (series / series.cummax() - 1) * 100
        ax.plot(dd.index, dd.values, color=color, linewidth=1.4, label=label)
    ax.axhline(0, color="#7f7f7f", linewidth=0.8)
    ax.set_ylabel("Below previous peak, %", fontsize=9, color="#404040")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _style(ax)
    return ax
