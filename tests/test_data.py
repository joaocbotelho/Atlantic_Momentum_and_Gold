import numpy as np
import pandas as pd
import pytest

from psi_top5 import data
from psi_top5.config import Settings
from psi_top5 import constituents


# --- extracting fields from a yfinance download ---------------------------

def test_field_multiindex_keeps_requested_order_and_missing_tickers():
    idx = pd.to_datetime(["2020-01-02", "2020-01-03"])
    cols = pd.MultiIndex.from_product([["Adj Close", "Close"], ["B.LS", "A.LS"]])
    raw = pd.DataFrame(np.arange(8.0).reshape(2, 4), index=idx, columns=cols)
    out = data._field(raw, "Close", ["A.LS", "B.LS", "MISSING.LS"])
    assert list(out.columns) == ["A.LS", "B.LS", "MISSING.LS"]
    assert out["A.LS"].tolist() == [3.0, 7.0]
    assert out["MISSING.LS"].isna().all()


def test_field_empty_download_gives_nan_columns():
    out = data._field(pd.DataFrame(), "Close", ["A.LS"])
    assert list(out.columns) == ["A.LS"] and out.empty


def test_field_removes_timezone():
    idx = pd.date_range("2020-01-02", periods=2, tz="Europe/Lisbon")
    cols = pd.MultiIndex.from_product([["Close"], ["A.LS"]])
    raw = pd.DataFrame([[1.0], [2.0]], index=idx, columns=cols)
    out = data._field(raw, "Close", ["A.LS"])
    assert out.index.tz is None


def test_end_date_is_included():
    assert data._end_exclusive("2026-10-30") == "2026-10-31"


# --- calendar alignment ----------------------------------------------------

def test_align_fills_gaps_only_with_past_prices():
    cal = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    prices = pd.DataFrame({"A": [1.0, np.nan, 3.0]},
                          index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-07"]))
    out = data.align_to_calendar(prices, cal)
    # 3 Jan was NaN and 6 Jan absent: both take the last known price (1.0), never 3.0
    assert out["A"].tolist() == [1.0, 1.0, 1.0, 3.0]


def test_align_does_not_fill_after_delisting_or_before_listing():
    cal = pd.bdate_range("2020-01-01", "2020-01-10")
    prices = pd.DataFrame({"A": [5.0, 6.0]}, index=pd.to_datetime(["2020-01-03", "2020-01-06"]))
    out = data.align_to_calendar(prices, cal)
    assert out.loc[:"2020-01-02", "A"].isna().all()   # not listed yet
    assert out.loc["2020-01-07":, "A"].isna().all()   # no longer listed
    assert out.loc["2020-01-03", "A"] == 5.0


def test_align_uses_prices_from_days_outside_the_calendar():
    # A gold price on a Saturday-like non-Lisbon day must carry to the next Lisbon day
    cal = pd.to_datetime(["2020-01-02", "2020-01-06"])
    gold = pd.Series([10.0, 11.0, 12.0], index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]))
    out = data.align_to_calendar(gold, cal)
    assert out.tolist() == [10.0, 12.0]


def test_trading_day_helpers(calendar):
    assert data.first_trading_day(calendar, 2016) == pd.Timestamp("2016-01-01")  # bdate calendar
    assert data.last_trading_day(calendar, 2015) == pd.Timestamp("2015-12-31")
    with pytest.raises(ValueError):
        data.first_trading_day(calendar, 2030)


# --- risk-free rate --------------------------------------------------------

ECB_SAMPLE = """KEY,FREQ,REF_AREA,CURRENCY,PROVIDER_FM,INSTRUMENT_FM,PROVIDER_FM_ID,DATA_TYPE_FM,TIME_PERIOD,OBS_VALUE,OBS_STATUS
FM.M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA,M,U2,EUR,RT,MM,EURIBOR3MD_,HSTA,2016-01,-0.146,A
FM.M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA,M,U2,EUR,RT,MM,EURIBOR3MD_,HSTA,2016-02,-0.184,A
"""

FRED_SAMPLE = """observation_date,IR3TIB01EZM156N
2016-01-01,-0.15
2016-02-01,-0.18
"""


def test_parse_ecb_csv():
    s = data.parse_rate_csv(ECB_SAMPLE)
    assert list(s.index) == [pd.Timestamp("2016-01-31"), pd.Timestamp("2016-02-29")]
    assert s.iloc[0] == pytest.approx(-0.146)


def test_parse_fred_csv():
    s = data.parse_rate_csv(FRED_SAMPLE)
    assert list(s.index) == [pd.Timestamp("2016-01-31"), pd.Timestamp("2016-02-29")]
    assert s.iloc[1] == pytest.approx(-0.18)


def test_parse_rejects_empty_values():
    with pytest.raises(ValueError):
        data.parse_rate_csv("TIME_PERIOD,OBS_VALUE\n2016-01,\n")


# --- quality checks and coverage -------------------------------------------

def test_quality_report_flags_problems(calendar):
    prices = pd.DataFrame(index=calendar)
    prices["GOOD"] = 10.0
    prices["JUMP"] = 10.0
    prices.loc["2020-03-02":, "JUMP"] = 20.0          # +100% in one day
    prices["NONE"] = np.nan
    prices["STOPS"] = 10.0
    prices.loc["2019-01-01":, "STOPS"] = np.nan
    rep = data.quality_report(prices, calendar, "2026-10-30")
    assert rep.loc["GOOD", "status"] == "ok"
    assert "daily move" in rep.loc["JUMP", "status"]
    assert rep.loc["JUMP", "largest_move_date"] == pd.Timestamp("2020-03-02").date()
    assert rep.loc["NONE", "status"] == "no data"
    assert "prices stop on 2018-12-31" in rep.loc["STOPS", "status"]


def test_coverage_by_year(fake_stock_close):
    cov = data.coverage_by_year(fake_stock_close, Settings())
    by = cov.set_index(["year", "ticker"])
    assert by.loc[(2017, "CEMG.LS"), "status"] == "no data on Yahoo"
    assert by.loc[(2017, "CTT.LS"), "status"] == "history too short"   # no price end of 2015
    assert by.loc[(2018, "CTT.LS"), "status"] == "eligible"
    assert by.loc[(2017, "BPI.LS"), "status"] == "eligible"
    assert not by.loc[(2017, "BPI.LS"), "price_at_end_of_year"]          # delisted mid-2017
    # signal return = price end t-1 / price end t-2 - 1
    s = fake_stock_close["EDP.LS"]
    expected = s["2018-12-31"] / s["2017-12-29"] - 1
    assert by.loc[(2019, "EDP.LS"), "signal_return"] == pytest.approx(expected)
    # every member of every year is listed exactly once
    assert len(cov) == sum(len(constituents.members(y)) for y in range(2016, 2027))


def test_coverage_summary(fake_stock_close):
    summ = data.coverage_summary(data.coverage_by_year(fake_stock_close, Settings()))
    assert summ.loc[2016, "psi_members"] == 17
    assert "CTT" in summ.loc[2016, "left_out"]
    assert summ.loc[2025, "left_out"] == "none"


# --- assembling everything ------------------------------------------------

def test_build_market_data_calendar_comes_from_stocks(fake_stock_close, calendar):
    stocks = fake_stock_close.drop(pd.Timestamp("2020-12-24"))   # a Lisbon holiday
    stocks.loc["2021-03-01", "EDP.LS"] = np.nan                  # one stock missing one day
    bench = pd.Series(100.0, index=calendar).drop(pd.Timestamp("2021-03-02"))  # PSI missing a day
    gold = pd.Series(50.0, index=calendar).drop(pd.Timestamp("2020-12-28"))
    rf = pd.Series(0.0, index=pd.date_range("2014-12-31", "2026-10-31", freq="ME"))
    md = data.build_market_data(stocks, stocks, gold, bench, rf, "test")
    assert pd.Timestamp("2020-12-24") not in md.close.index      # holiday: not a trading day
    assert pd.Timestamp("2021-03-01") in md.close.index           # one missing stock is not a holiday
    assert md.close.loc["2021-03-01", "EDP.LS"] == md.close.loc["2021-02-26", "EDP.LS"]
    assert md.benchmark["2021-03-02"] == 100.0                    # PSI gap filled from the day before
    assert md.gold["2020-12-28"] == 50.0
    assert md.close.index.equals(md.benchmark.index)
    assert md.close.index[0] == pd.Timestamp("2014-12-01")
    assert md.close.index[-1] == pd.Timestamp("2026-10-30")


def test_build_market_data_stops_if_benchmark_starts_late(fake_stock_close, calendar):
    bench = pd.Series(100.0, index=calendar[calendar >= "2016-01-01"])
    gold = pd.Series(50.0, index=calendar)
    with pytest.raises(RuntimeError, match="no price on"):
        data.build_market_data(fake_stock_close, fake_stock_close, gold, bench,
                               pd.Series(dtype=float), "test")


def test_lisbon_calendar_ignores_stray_rows():
    idx = pd.bdate_range("2020-01-01", "2020-01-10")
    prices = pd.DataFrame({"A": 1.0, "B": 1.0, "C": 1.0}, index=idx)
    prices.loc["2020-01-06", ["A", "B"]] = np.nan                 # only C has a price: stray row
    cal = data.lisbon_calendar(prices)
    assert pd.Timestamp("2020-01-06") not in cal
    assert len(cal) == len(idx) - 1


def test_build_market_data_stops_without_benchmark(fake_stock_close):
    with pytest.raises(RuntimeError, match="benchmark"):
        data.build_market_data(fake_stock_close, fake_stock_close,
                               pd.Series(dtype=float), pd.Series(dtype=float),
                               pd.Series(dtype=float), "test")


def test_build_market_data_stops_without_gold(fake_stock_close, calendar):
    bench = pd.Series(100.0, index=calendar)
    with pytest.raises(RuntimeError, match="gold"):
        data.build_market_data(fake_stock_close, fake_stock_close,
                               pd.Series(np.nan, index=calendar), bench,
                               pd.Series(dtype=float), "test")


def test_download_retries_empty_tickers(monkeypatch):
    """A ticker that comes back empty is asked for again once."""
    import sys, types
    calls = []
    idx = pd.to_datetime(["2020-01-02", "2020-01-03"])

    def fake_download(names, **kw):
        calls.append(list(names))
        cols = {}
        for t in names:
            ok = t == "A.LS" or len(calls) > 1          # B.LS only answers the 2nd time
            vals = [1.0, 2.0] if ok else [np.nan, np.nan]
            cols[("Close", t)] = vals
            cols[("Adj Close", t)] = vals
        return pd.DataFrame(cols, index=idx)

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=fake_download))
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    close, adj = data.download_prices(["A.LS", "B.LS"], "2020-01-01", "2020-01-03")
    assert calls == [["A.LS", "B.LS"], ["B.LS"]]
    assert close["B.LS"].tolist() == [1.0, 2.0]
    assert list(close.columns) == ["A.LS", "B.LS"]


def test_benchmark_falls_back_to_next_ticker(monkeypatch):
    def fake_prices(tickers, start, end):
        t = tickers[0]
        idx = pd.to_datetime(["2020-01-02"])
        val = 5000.0 if t == "^PSI20" else np.nan      # first candidate empty
        df = pd.DataFrame({t: [val]}, index=idx)
        return df, df
    monkeypatch.setattr(data, "download_prices", fake_prices)
    series, used = data.download_benchmark(Settings(benchmark_ticker="PSI20.LS"))
    assert used == "^PSI20" and series.iloc[0] == 5000.0


def test_benchmark_error_lists_tickers_tried(monkeypatch):
    def fake_prices(tickers, start, end):
        df = pd.DataFrame({tickers[0]: [np.nan]}, index=pd.to_datetime(["2020-01-02"]))
        return df, df
    monkeypatch.setattr(data, "download_prices", fake_prices)
    with pytest.raises(RuntimeError, match="PSI20.LS"):
        data.download_benchmark(Settings())


# --- total return benchmark (D4, changed 29 Nov 2026) ---------------------

def _inputs(calendar):
    gold = pd.Series(50.0, index=calendar)
    bench = pd.Series(100.0, index=calendar)
    rf = pd.Series(0.0, index=pd.date_range("2014-12-31", "2026-10-31", freq="ME"))
    return gold, bench, rf


def test_total_return_index_is_kept_when_it_covers_the_backtest(fake_stock_close, calendar):
    gold, bench, rf = _inputs(calendar)
    tr = pd.Series(200.0, index=calendar[calendar >= "2015-06-01"])   # history before 2016 not needed
    md = data.build_market_data(fake_stock_close, fake_stock_close, gold, bench, rf, "test",
                                benchmark_tr=tr)
    assert md.benchmark_tr is not None and md.benchmark_tr_ticker == "^BVLG"
    assert md.notes == []
    assert md.benchmark_tr.loc["2016-01-04":].notna().all()


@pytest.mark.parametrize("tr_start", [None, "2017-03-01"])
def test_total_return_index_dropped_with_a_note_if_missing_or_late(fake_stock_close, calendar, tr_start):
    gold, bench, rf = _inputs(calendar)
    tr = None if tr_start is None else pd.Series(200.0, index=calendar[calendar >= tr_start])
    md = data.build_market_data(fake_stock_close, fake_stock_close, gold, bench, rf, "test",
                                benchmark_tr=tr)
    assert md.benchmark_tr is None and md.benchmark_tr_ticker == ""
    assert len(md.notes) == 1 and "PSI price index" in md.notes[0]
