"""Performance measures asked for in the assignment, and how they are computed.

All measures use MONTHLY returns (decision D9): the value at the end of each
month divided by the value at the end of the month before, minus 1. The first
month runs from the start date (4 Jan 2016) to the end of January 2016.

Notation, per month: r = strategy return, b = PSI return, f = risk-free return
(3-month Euribor / 12). "Excess return" = r - f.

  Average annual return    mean(r) x 12
  Compound annual growth   (final value / start value) ^ (1 / years) - 1
  Volatility               standard deviation of r x sqrt(12)
  Sharpe ratio             mean(r - f) x 12 / (st. dev. of (r - f) x sqrt(12))
  Beta (monthly, not annualised)
                           slope of the regression (r - f) = alpha + beta (b - f)
  Jensen's alpha           intercept of that regression x 12
  Tracking error           standard deviation of (r - b) x sqrt(12)
  Information ratio        mean(r - b) x 12 / tracking error
  Maximum drawdown         largest fall from a peak to a later low, on daily values

Standard deviations use n - 1 (sample), as Excel's STDEV.S.
"""

import math

import numpy as np
import pandas as pd

MONTHS_PER_YEAR = 12

ASSUMPTIONS = [
    "Monthly returns from month-end values; annualised with 12 months per year.",
    "Risk-free rate: 3-month Euribor, monthly average (ECB), divided by 12 for a monthly rate.",
    "Average annual return is the arithmetic mean of monthly returns x 12; the compound "
    "annual growth rate is also shown because it is what the investor actually earned.",
    "Beta and alpha come from an ordinary least squares regression of the strategy's monthly "
    "excess returns on the PSI's monthly excess returns. Beta is not annualised; alpha is x 12.",
    "Information ratio: annualised mean of (strategy - PSI) monthly returns divided by the "
    "annualised standard deviation of that difference (tracking error).",
    "Sample standard deviations (n - 1).",
    "Each strategy is measured against the benchmark of its own kind: with dividends against "
    "the PSI All-Share Gross Return index, price only against the PSI price index.",
]


def monthly_returns(values: pd.Series) -> pd.Series:
    """Month-end to month-end returns of a daily value series.
    The first month starts from the first day's value."""
    month_end = values.resample("ME").last()
    previous = month_end.shift(1)
    previous.iloc[0] = values.iloc[0]
    return (month_end / previous - 1).rename(values.name)


def align_risk_free(rf_monthly: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Risk-free return for each month of `index`. A month the ECB has not
    published yet takes the last published value (reported in `notes`)."""
    rf = rf_monthly.copy()
    rf.index = rf.index.to_period("M")
    months = index.to_period("M")
    out = rf.reindex(months)
    if out.isna().any():
        out = out.ffill()
    if out.isna().any():
        raise ValueError("Risk-free rate missing at the start of the period")
    out.index = index
    return out.rename("rf")


def regression(y: pd.Series, x: pd.Series) -> dict:
    """Ordinary least squares y = a + b x, with the t-test of a = 0."""
    n = len(y)
    x_mean, y_mean = x.mean(), y.mean()
    sxx = ((x - x_mean) ** 2).sum()
    beta = ((x - x_mean) * (y - y_mean)).sum() / sxx
    alpha = y_mean - beta * x_mean
    resid = y - alpha - beta * x
    s2 = (resid ** 2).sum() / (n - 2)
    se_alpha = math.sqrt(s2 * (1 / n + x_mean ** 2 / sxx))
    if se_alpha == 0:  # perfect fit (e.g. the PSI against itself): no test possible
        t_alpha = p_alpha = float("nan")
    else:
        t_alpha = alpha / se_alpha
        try:
            from scipy import stats
            p_alpha = 2 * stats.t.sf(abs(t_alpha), df=n - 2)
        except ImportError:  # normal approximation, fine for n > 100
            p_alpha = math.erfc(abs(t_alpha) / math.sqrt(2))
    r2 = 1 - (resid ** 2).sum() / ((y - y_mean) ** 2).sum()
    return {"alpha": alpha, "beta": beta, "t_alpha": t_alpha, "p_alpha": p_alpha,
            "r_squared": r2, "n": n}


def max_drawdown(values: pd.Series) -> tuple:
    """(largest fall from a peak, date of the peak, date of the low)."""
    peak = values.cummax()
    dd = values / peak - 1
    low_day = dd.idxmin()
    peak_day = values.loc[:low_day].idxmax()
    return dd.min(), peak_day, low_day


def measures(values: pd.Series, bench_values: pd.Series, rf_monthly: pd.Series) -> dict:
    """All measures for one daily value series against the PSI."""
    r = monthly_returns(values)
    b = monthly_returns(bench_values).reindex(r.index)
    f = align_risk_free(rf_monthly, r.index)
    years = (values.index[-1] - values.index[0]).days / 365.25
    excess = r - f
    active = r - b
    reg = regression(excess, b - f)
    mdd, peak_day, low_day = max_drawdown(values)
    vol = r.std(ddof=1) * math.sqrt(MONTHS_PER_YEAR)
    te = active.std(ddof=1) * math.sqrt(MONTHS_PER_YEAR)
    return {
        "Average annual return": r.mean() * MONTHS_PER_YEAR,
        "Compound annual growth rate": (values.iloc[-1] / values.iloc[0]) ** (1 / years) - 1,
        "Volatility (annualised)": vol,
        "Sharpe ratio": excess.mean() * MONTHS_PER_YEAR / (excess.std(ddof=1) * math.sqrt(MONTHS_PER_YEAR)),
        "Beta vs benchmark (monthly)": reg["beta"],
        "Alpha vs benchmark (annualised)": reg["alpha"] * MONTHS_PER_YEAR,
        "Alpha p-value": reg["p_alpha"],
        "Tracking error vs benchmark": te,
        "Information ratio": active.mean() * MONTHS_PER_YEAR / te if te > 0 else np.nan,
        "Maximum drawdown": mdd,
        "Maximum drawdown period": f"{peak_day:%b %Y} to {low_day:%b %Y}",
        "Final value of 1 euro": values.iloc[-1] / values.iloc[0],
        "Months": len(r),
    }


def _benchmark_column(result, bench_measures: dict) -> dict:
    """Measures of a benchmark against itself: beta 1, and alpha, tracking
    error and information ratio are not meaningful (shown as empty)."""
    for k in ("Alpha vs benchmark (annualised)", "Alpha p-value", "Tracking error vs benchmark", "Information ratio"):
        bench_measures[k] = np.nan
    return bench_measures


def performance_table(result, rf_monthly: pd.Series, result_with_dividends=None) -> pd.DataFrame:
    """The table for the prospectus.

    With one result: columns "Strategy" and "PSI" (its own benchmark).
    With `result_with_dividends` (main view since 29 Nov 2026): four columns,
    two like-for-like pairs. Each strategy's beta, alpha, tracking error and
    information ratio are measured against the benchmark next to it:
      "Strategy with dividends" vs "PSI All-Share GR" (or, if that index
                                   was not available, "PSI equal weight, with dividends"),
      "Strategy, price only"    vs "PSI, price only".
    """
    def pair(res, strat_name, bench_name):
        return {strat_name: measures(res.value, res.benchmark, rf_monthly),
                bench_name: _benchmark_column(res, measures(res.benchmark, res.benchmark, rf_monthly))}

    if result_with_dividends is None:
        return pd.DataFrame(pair(result, "Strategy", "PSI"))
    label = getattr(result_with_dividends, "benchmark_label", "")
    bench_name = "PSI All-Share GR" if label.startswith("PSI All-Share") else "PSI equal weight, with dividends"
    cols = pair(result_with_dividends, "Strategy with dividends", bench_name)
    cols.update(pair(result, "Strategy, price only", "PSI, price only"))
    return pd.DataFrame(cols)


PERCENT_ROWS = {"Average annual return", "Compound annual growth rate", "Volatility (annualised)",
                "Alpha vs benchmark (annualised)", "Tracking error vs benchmark", "Maximum drawdown"}


def format_table(table: pd.DataFrame) -> pd.DataFrame:
    """Readable version: percentages with one decimal, ratios with two."""
    def fmt(row_name, v):
        if isinstance(v, str):
            return v
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        if row_name in PERCENT_ROWS:
            return f"{v * 100:.1f}%"
        if row_name == "Months":
            return f"{int(v)}"
        if row_name == "Alpha p-value":
            return f"{v:.2f}"
        return f"{v:.2f}"
    return pd.DataFrame({c: [fmt(i, table.at[i, c]) for i in table.index] for c in table.columns},
                        index=table.index)


def interpret(table: pd.DataFrame, strategy_col: str = None, bench_col: str = None) -> list:
    """One plain-English sentence per measure, for a client, from the numbers.
    By default it reads the first two columns (the main strategy and its benchmark)."""
    strategy_col = strategy_col or table.columns[0]
    bench_col = bench_col or table.columns[1]
    s, p = table[strategy_col], table[bench_col]
    bn = bench_col
    out = [
        f"Average annual return: the strategy earned on average {s['Average annual return']:.1%} a year "
        f"({bn} {p['Average annual return']:.1%}). Compounded, 1 euro grew at {s['Compound annual growth rate']:.1%} "
        f"a year ({bn} {p['Compound annual growth rate']:.1%}).",
        f"Volatility: the strategy's value swung by about {s['Volatility (annualised)']:.1%} a year "
        f"({bn} {p['Volatility (annualised)']:.1%}). "
        + ("It was the calmer of the two." if s['Volatility (annualised)'] < p['Volatility (annualised)']
           else "It was the bumpier of the two."),
        f"Sharpe ratio: each unit of risk earned {s['Sharpe ratio']:.2f} units of return above the "
        f"risk-free rate ({bn} {p['Sharpe ratio']:.2f}); higher is better.",
        f"Beta: when the {bn} moved 1% in a month, the strategy moved on average {s['Beta vs benchmark (monthly)']:.2f}%. "
        + ("It is less exposed to the Portuguese market than the index itself, partly because of the gold."
           if s['Beta vs benchmark (monthly)'] < 1 else "It amplifies the market's moves."),
        f"Alpha: after accounting for its market exposure, the strategy earned "
        f"{abs(s['Alpha vs benchmark (annualised)']):.1%} a year "
        f"{'more' if s['Alpha vs benchmark (annualised)'] >= 0 else 'less'} than expected. " + (
            f"With a p-value of {s['Alpha p-value']:.2f}, this is not statistically different from zero: "
            "it could be luck." if s['Alpha p-value'] > 0.05 else
            f"With a p-value of {s['Alpha p-value']:.2f}, this is statistically significant at 5%."),
        f"Information ratio: {s['Information ratio']:.2f}. On average the strategy returned "
        f"{abs(s['Average annual return'] - p['Average annual return']):.1%} a year "
        f"{'more' if s['Average annual return'] >= p['Average annual return'] else 'less'} than the {bn}, "
        f"while deviating from it by {s['Tracking error vs benchmark']:.1%} a year (tracking error). " + (
            "A negative value means it did worse than the index on average." if s['Information ratio'] < 0 else
            "A value of 0.5 or more indicates a consistent edge over the index." if s['Information ratio'] >= 0.5 else
            "Below 0.5, the edge is small compared with how far the strategy strays from the index."),
        f"Maximum drawdown: the worst fall was {s['Maximum drawdown']:.1%} ({s['Maximum drawdown period']}), "
        f"against {p['Maximum drawdown']:.1%} for the {bn}. This is the loss a client should be ready to sit through.",
    ]
    return out


def monthly_table(result, rf_monthly: pd.Series) -> pd.DataFrame:
    """Monthly returns of the strategy, the PSI and the risk-free rate, side by side."""
    r = monthly_returns(result.value)
    return pd.DataFrame({
        "strategy": r,
        "PSI": monthly_returns(result.benchmark).reindex(r.index),
        "risk_free": align_risk_free(rf_monthly, r.index),
    })


def export_check_workbook(result, rf_monthly: pd.Series, path: str) -> str:
    """Excel file with the monthly returns and the measures recomputed with
    Excel formulas, so the group can check the Python numbers by hand."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    m = monthly_table(result, rf_monthly)
    wb = Workbook()
    ws = wb.active
    ws.title = "Monthly returns"
    ws.append(["Month end", "Strategy", "Benchmark", "Risk-free", "Strategy excess", "Benchmark excess", "Strategy - benchmark"])
    for i, (d, row) in enumerate(m.iterrows(), start=2):
        ws.append([d.date(), row["strategy"], row["PSI"], row["risk_free"],
                   f"=B{i}-D{i}", f"=C{i}-D{i}", f"=B{i}-C{i}"])
    last = len(m) + 1
    rng = lambda c: f"'Monthly returns'!{c}2:{c}{last}"  # noqa: E731

    py = performance_table(result, rf_monthly)["Strategy"]   # vs the result's own benchmark
    ws2 = wb.create_sheet("Check")
    ws2.append(["Measure", "Excel formula", "Python", "Difference"])
    for c in ws2[1]:
        c.font = Font(bold=True)
    rows = [
        ("Average annual return", f"=AVERAGE({rng('B')})*12"),
        ("Volatility (annualised)", f"=STDEV({rng('B')})*SQRT(12)"),
        ("Sharpe ratio", f"=AVERAGE({rng('E')})*12/(STDEV({rng('E')})*SQRT(12))"),
        ("Beta vs benchmark (monthly)", f"=SLOPE({rng('E')},{rng('F')})"),
        ("Alpha vs benchmark (annualised)", f"=INTERCEPT({rng('E')},{rng('F')})*12"),
        ("Information ratio", f"=AVERAGE({rng('G')})*12/(STDEV({rng('G')})*SQRT(12))"),
    ]
    for i, (name, formula) in enumerate(rows, start=2):
        ws2.append([name, formula, float(py[name]), f"=B{i}-C{i}"])
    ws2.column_dimensions["A"].width = 30
    ws2.column_dimensions["B"].width = 16
    ws2.column_dimensions["C"].width = 16
    wb.save(path)
    return path
