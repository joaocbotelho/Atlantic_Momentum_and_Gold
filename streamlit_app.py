"""PSI Top 5 Momentum with Gold: what would have happened to your money.

Streamlit app for the prospectus client. It runs the same engine as the
notebook (folder psi_top5/), so the numbers are the same: with 1 euro from
the first trading day of 2016 and no top-ups, the final values match the
notebook's backtest exactly.

The strategy rule is fixed. The client chooses only the amount, the entry
date and a monthly top-up.

Run locally:  streamlit run streamlit_app.py
"""

import datetime as dt

import altair as alt
import pandas as pd
import streamlit as st

from psi_top5 import data, investor, metrics, strategy
from psi_top5.config import Settings

SETTINGS = Settings()
ACCENT, ACCENT_LIGHT, GREY, GREY_LIGHT, INK = "#1f4e79", "#7fa7cc", "#7f7f7f", "#bfbfbf", "#404040"

st.set_page_config(page_title="PSI Top 5 Momentum with Gold", layout="wide")


# ---------------------------------------------------------------------------
# Data (downloaded once, kept for 24 hours)
# ---------------------------------------------------------------------------

@st.cache_resource(ttl=24 * 3600, show_spinner="Downloading prices from Yahoo Finance and the ECB (about a minute, only the first time)...")
def load_data():
    return data.load_market_data(SETTINGS)


@st.cache_data(show_spinner=False)
def run(entry: dt.date, initial: float, monthly: float):
    md = load_data()
    div = investor.simulate_investor(md, SETTINGS, entry, initial, monthly, with_dividends=True)
    price = investor.simulate_investor(md, SETTINGS, entry, initial, monthly, with_dividends=False)
    return div, price, md.rf_monthly


def eur(x: float) -> str:
    return f"-€{-x:,.0f}" if x < 0 else f"€{x:,.0f}"


def signed_eur(x: float) -> str:
    return f"-€{-x:,.0f}" if x < 0 else f"+€{x:,.0f}"


def pct(x: float) -> str:
    return f"{x:.1%}"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

end = pd.Timestamp(SETTINGS.end_date)
try:
    md_all = load_data()
except Exception as exc:  # network or data problem: say it plainly
    st.error(f"The data could not be downloaded from Yahoo Finance / the ECB: {exc}. "
             "Please reload the page in a minute.")
    st.stop()
first_day = strategy.rebalance_date(md_all.close.index, SETTINGS.start_year).date()

st.sidebar.header("Your investment")
initial = st.sidebar.number_input("Amount invested at the start (€)", min_value=100,
                                  max_value=10_000_000, value=10_000, step=1_000)
entry = st.sidebar.date_input("Date you start investing", value=first_day,
                              min_value=first_day,
                              max_value=(end - pd.DateOffset(years=1)).date(),
                              help=f"Any day from {first_day:%d %b %Y}. If it is not a trading day, "
                                   "the investment is made on the next one.")
monthly = st.sidebar.number_input("Monthly top-up (€)", min_value=0, max_value=1_000_000,
                                  value=0, step=50,
                                  help="Invested on the first trading day of every month after "
                                       "the start, split by the strategy's weights.")
st.sidebar.markdown(
    "**Fixed by the strategy:** 5 PSI stocks with the best return in the previous "
    "year, 17% each, and 15% gold; rebuilt on the first trading day of January; "
    f"{SETTINGS.transaction_cost:.2%} cost on every euro traded."
)

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

st.title("PSI Top 5 Momentum with Gold")
st.markdown(
    "What would have happened to your money, compared with the Portuguese stock market. "
    f"**These are past results ({pd.Timestamp(entry):%d %b %Y} to {end:%d %b %Y}), "
    "not a forecast.** Past performance does not guarantee future returns."
)

try:
    res, res_px, rf = run(entry, float(initial), float(monthly))
except Exception as exc:
    st.error(f"The simulation failed: {exc}")
    st.stop()

s = investor.summary(res, res_px)
s_px = investor.summary(res_px)
start = res.value.index[0]

# ---------------------------------------------------------------------------
# Headline numbers
# ---------------------------------------------------------------------------

c1, c2, c3, c4 = st.columns(4)
c1.metric("You put in", eur(s["Total invested"]))
c2.metric("Worth today with the strategy", eur(s["Value today, strategy"]),
          signed_eur(s["Gain, strategy"]))
c3.metric("Worth today in the market", eur(s["Value today, benchmark"]),
          signed_eur(s["Gain, benchmark"]),
          help=f"Same euros, same days, in the {res.bench_label} (dividends reinvested).")
c4.metric("Worst fall along the way", pct(s["Worst fall (time-weighted)"]),
          help="Largest drop from a peak to a later low of the strategy's value, "
               "not counting top-ups.")
c4.caption(s["Worst fall period"])

c5, c6, c7, _ = st.columns(4)
c5.metric("Your annual return, strategy", pct(s["Annual return on your money (IRR), strategy"]),
          help="Internal rate of return of your own cash flows (start amount and top-ups).")
c6.metric("Your annual return, market", pct(s["Annual return on your money (IRR), benchmark"]))
c7.metric("Strategy without dividends", eur(s["Value today, strategy without dividends"]),
          help="The same stocks, if dividends were not reinvested.")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_chart, tab_year, tab_measures, tab_stocks, tab_how = st.tabs(
    ["Your money over time", "Year by year", "Risk and return measures", "Stocks held", "How it works"])

with tab_chart:
    view = st.radio("Show", ["Your money in euros", "Value of 1 euro invested at the start"],
                    horizontal=True, label_visibility="collapsed")
    if view == "Your money in euros":
        lines = {
            "Strategy, dividends reinvested": res.value,
            f"Market: {res.bench_label}": res.bench_value,
            "Strategy, without dividends": res_px.value,
            "Market: PSI index, without dividends": res_px.bench_value,
            "Money you put in": res.invested,
        }
        y_title, fmt = "Euros", ",.0f"
    else:
        lines = {
            "Strategy, dividends reinvested": res.nav,
            f"Market: {res.bench_label}": res.bench_nav,
            "Strategy, without dividends": res_px.nav,
            "Market: PSI index, without dividends": res_px.bench_nav,
        }
        y_title, fmt = "Value of 1 euro", ".2f"
    names = list(lines)
    colors = [ACCENT, GREY, ACCENT_LIGHT, GREY_LIGHT, INK][:len(names)]
    dashes = [[1, 0], [1, 0], [5, 3], [5, 3], [2, 2]][:len(names)]
    long = (pd.DataFrame(lines).rename_axis("Date").reset_index()
            .melt("Date", var_name="Series", value_name="Value"))
    chart = (alt.Chart(long).mark_line(strokeWidth=1.8)
             .encode(x=alt.X("Date:T", title=None, axis=alt.Axis(format="%Y", tickCount="year")),
                     y=alt.Y("Value:Q", title=y_title, axis=alt.Axis(format=fmt)),
                     color=alt.Color("Series:N", scale=alt.Scale(domain=names, range=colors),
                                     legend=alt.Legend(orient="top", columns=2, title=None, labelLimit=420)),
                     strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=names, range=dashes),
                                               legend=None),
                     tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Series:N",
                              alt.Tooltip("Value:Q", format=fmt)])
             .properties(height=430).interactive(bind_y=False))
    st.altair_chart(chart, width="stretch")
    st.caption("Daily values. Drag to move, scroll to zoom, double-click to reset. "
               "Source: Yahoo Finance; own calculations.")

with tab_year:
    y = investor.yearly_table(res)
    y_px = investor.yearly_table(res_px)
    y["Return, strategy without dividends"] = y_px["Return, strategy"]
    y["Return, PSI without dividends"] = y_px["Return, benchmark"]
    y["Strategy ahead of market"] = y["Return, strategy"] - y["Return, benchmark"]
    show = y.copy()
    for c in ["Money put in", "Value at year end, strategy", "Value at year end, benchmark"]:
        show[c] = y[c].map(eur)
    for c in [c for c in y.columns if c.startswith("Return") or c.startswith("Strategy ahead")]:
        show[c] = y[c].map(pct)
    show.index = show.index.astype(str)
    st.dataframe(show, width="stretch", height=36 * (len(show) + 1) + 4)
    st.caption(f"The first year starts on {start:%d %b %Y} and {end.year} ends on {end:%d %b %Y}. "
               "Returns are for the strategy itself, not counting your top-ups as gains.")

with tab_measures:
    table = investor.measures_table(res, rf, res_px)
    st.dataframe(metrics.format_table(table), width="stretch", height=36 * (len(table) + 1) + 4)
    st.markdown("**What the numbers mean**")
    for line in metrics.interpret(table):
        st.markdown(f"- {line}")
    with st.expander("How they are computed"):
        st.markdown(
            "- Measured from your start date, on monthly returns of the strategy's unit value, "
            "so top-ups do not count as returns (the way fund reports do it).\n"
            + "\n".join(f"- {a}" for a in metrics.ASSUMPTIONS))

with tab_stocks:
    st.dataframe(res.picks.rename(columns={"stocks": "Stocks held (17% each after each January)"}),
                 width="stretch", height=36 * (len(res.picks) + 1) + 4)
    st.caption("Each January the strategy buys the 5 PSI members with the highest price "
               "return in the previous calendar year. 15% is always in gold (Xetra-Gold, in euros).")

with tab_how:
    st.markdown(
        f"""
**The rule.** On the first trading day of each January, take the companies in the PSI at
that date and rank them by their price return in the previous calendar year. Buy the best
5, 17% each, and put 15% in physical gold (Xetra-Gold, `4GLD.DE`, in euros). Hold until
the next January, then rebuild the portfolio.

**Your top-ups** are invested on the first trading day of each month, split by these
weights (of €100, €17 into each stock and €15 into gold), paying the same
{SETTINGS.transaction_cost:.2%} cost. In January everything goes back to 17% and 15%.

**The market** is the {res.bench_label}, with dividends reinvested. It receives the same
euros on the same days as the strategy. The PSI index without dividends is shown for the
like-for-like comparison with the strategy without dividends.

**Data.** Daily prices from Yahoo Finance; 3-month Euribor from the European Central Bank
as the risk-free rate. Data is downloaded when the app starts; nothing is stored. The
period ends on {end:%d %b %Y}, as in the prospectus.

**Limits.** Five stocks of one small market is a concentrated portfolio; taxes are not
included; past results do not guarantee future returns. See the prospectus for the full
discussion.
"""
    )
