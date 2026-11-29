"""All assumptions of the backtest in one place.

Every number that changes the results lives here, so the notebook, the app
and the tests all read the same values. The app changes some of them through
`Settings(...)`; nothing else in the code has hard-coded assumptions.

Decisions agreed with the group on 28 Nov 2026 (D1 to D10 in the planning doc):
  D2  first investment on the first trading day of 2016, fixed end date 30 Oct 2026
  D3  gold held through Xetra-Gold (4GLD.DE), already priced in euros
  D4  (changed 29 Nov 2026) main comparison: strategy WITH dividends
      reinvested against the PSI All-Share Gross Return index (^BVLG on
      Yahoo; the PSI GR itself is not on Yahoo). Its 2024 return was checked
      against the Euronext website. The price-only comparison (strategy
      without dividends vs the PSI price index, PSI20.LS) is kept as a
      second view, and all PSI members in equal parts with dividends is
      shown as a third reference
  D5  risk-free rate: 3-month Euribor, monthly, from the ECB data API
  D6  transaction cost 0.20% of every euro traded (our estimate)
  D7  rebalance once a year, at the close of the first trading day of January
  D8  gold goes back to its fixed weight at every rebalance
  D9  performance measures computed on monthly returns
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Period. The first rebalance is the first trading day of `start_year`.
    # The momentum signal for year t uses the calendar year t-1, so prices are
    # downloaded from `data_start` (a few weeks before the end of start_year-2).
    start_year: int = 2016
    end_date: str = "2026-10-30"  # last day included in the backtest

    # Portfolio rule
    n_stocks: int = 5             # how many PSI stocks we buy each January
    gold_weight: float = 0.15     # the rest (85%) is split equally across the stocks

    # Costs: fraction of each euro bought or sold (0.002 = 0.20%)
    transaction_cost: float = 0.002

    # Tickers on Yahoo Finance
    gold_ticker: str = "4GLD.DE"   # Xetra-Gold, euro-denominated, backed by physical gold
    benchmark_ticker: str = "PSI20.LS"  # PSI index (price index, no dividends)
    benchmark_tr_ticker: str = "^BVLG"  # PSI All-Share Gross Return (dividends reinvested)

    @property
    def equity_weight(self) -> float:
        return 1.0 - self.gold_weight

    @property
    def stock_weight(self) -> float:
        """Weight of each individual stock right after a rebalance."""
        return self.equity_weight / self.n_stocks

    @property
    def data_start(self) -> str:
        """First date to download: early December two years before the start.

        Example: start_year 2016 -> 2014-12-01, so that the last close of 2014
        (needed for the 2015 return that picks the 2016 stocks) is included.
        """
        return f"{self.start_year - 2}-12-01"

    def validate(self) -> None:
        """Stop early with a clear message if a setting makes no sense."""
        if not 1 <= self.n_stocks <= 10:
            raise ValueError("n_stocks must be between 1 and 10")
        if not 0.0 <= self.gold_weight < 1.0:
            raise ValueError("gold_weight must be between 0 and 1 (excluding 1)")
        if not 0.0 <= self.transaction_cost <= 0.05:
            raise ValueError("transaction_cost must be between 0 and 5%")
        if self.start_year < 2016:
            raise ValueError(
                "start_year must be 2016 or later: the PSI composition is only "
                "documented from 2016 (see constituents.py)"
            )
        if int(self.end_date[:4]) <= self.start_year:
            raise ValueError("end_date must be after the start year")


# Risk-free rate: 3-month Euribor, monthly average, % per year (ECB data portal).
ECB_EURIBOR_3M_URL = (
    "https://data-api.ecb.europa.eu/service/data/FM/"
    "M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA?format=csvdata"
)
# Backup source if the ECB API does not answer: OECD 3-month interbank rate,
# euro area, monthly, % per year (FRED, St. Louis Fed).
FRED_EURO_3M_URL = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv?id=IR3TIB01EZM156N"
)

# Other Yahoo tickers tried, in order, if `benchmark_ticker` returns no data.
# (Yahoo renamed the PSI index in the past: "^PSI20" no longer works, checked
# in Colab on 28 Nov 2026.)
BENCHMARK_FALLBACKS = ("PSI20.LS", "^PSI20")

# Calendar-year returns published by Euronext, in % (PSI factsheet as of
# 30 Sep 2026), used to check the Yahoo series. "PSI All-Share" 2024: from
# the index levels on live.euronext.com read by the group on 29 Nov 2026
# (1730.88 in Jan 2024, 1489.41 in Jan 2025; price index, approximate dates).
PUBLISHED_RETURNS = {
    "source": "Euronext, PSI index factsheet as of 30 Sep 2026",
    "PSI": {2023: 11.71, 2024: -0.30, 2025: 29.58},
    "PSI GR": {2023: 16.03, 2024: 3.94, 2025: 35.46},
    "PSI All-Share": {2024: round((1489.41 / 1730.88 - 1) * 100, 2)},
}

# Data quality thresholds used by data.quality_report
MAX_DAILY_MOVE = 0.40   # flag daily moves larger than 40% (up or down)

DEFAULT_SETTINGS = Settings()
