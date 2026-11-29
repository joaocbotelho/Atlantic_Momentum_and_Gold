"""The Streamlit app runs, and with its defaults (10,000 euros from the first
trading day of 2016, no top-ups) it shows the notebook's backtest x 10,000."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from psi_top5 import backtest, data  # noqa: E402
from psi_top5.config import Settings  # noqa: E402
from psi_top5.data import MarketData  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


@pytest.fixture
def fake_md(fake_stock_close, calendar):
    gold = pd.Series(np.linspace(30, 60, len(calendar)), index=calendar)
    bench = pd.Series(np.linspace(5000, 7000, len(calendar)), index=calendar)
    tr = pd.Series(np.linspace(5000, 9000, len(calendar)), index=calendar)
    rf = pd.Series(0.0002, index=pd.date_range("2014-12-31", "2026-10-31", freq="ME"))
    return MarketData(close=fake_stock_close, adj_close=fake_stock_close * 1.0, gold=gold,
                      benchmark=bench, rf_monthly=rf, rf_source="test",
                      benchmark_tr=tr, benchmark_tr_ticker="^BVLG")


def test_app_defaults_match_the_notebook(monkeypatch, fake_md):
    monkeypatch.setattr(data, "load_market_data", lambda settings=None: fake_md)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    bt = backtest.run_backtest(fake_md, Settings(), with_dividends=True)
    worth = {m.label: m.value for m in at.metric}
    assert worth["You put in"] == "€10,000"
    assert worth["Worth with the strategy"] == f"€{bt.value.iloc[-1] * 10_000:,.0f}"
    market = f"€{bt.benchmark.iloc[-1] * 10_000:,.0f} in the market"
    assert any(market in c.value for c in at.caption)


def test_app_with_top_ups_and_late_entry(monkeypatch, fake_md):
    monkeypatch.setattr(data, "load_market_data", lambda settings=None: fake_md)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.number_input[1].set_value(200).run()
    at.date_input[0].set_value(pd.Timestamp("2020-06-15").date()).run()
    assert not at.exception
    worth = {m.label: m.value for m in at.metric}
    months = len(pd.period_range("2020-07", "2026-10", freq="M"))
    assert worth["You put in"] == f"€{10_000 + 200 * months:,.0f}"


def test_app_view_date_and_portuguese(monkeypatch, fake_md):
    monkeypatch.setattr(data, "load_market_data", lambda settings=None: fake_md)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.date_input[1].set_value(pd.Timestamp("2019-12-31").date()).run()
    assert not at.exception
    from psi_top5 import investor
    res = investor.simulate_investor(fake_md, Settings(), "2016-01-01", 10_000.0, 0.0, True,
                                     end_date="2019-12-31")
    worth = {m.label: m.value for m in at.metric}
    assert worth["Worth with the strategy"] == f"€{res.value.iloc[-1]:,.0f}"
    at.radio(key="lang").set_value("Português").run()
    assert not at.exception
    worth = {m.label: m.value for m in at.metric}
    assert worth["Vale com a estratégia"] == f"{res.value.iloc[-1]:,.0f} €".replace(",", " ")


def test_app_view_date_too_close_to_entry(monkeypatch, fake_md):
    monkeypatch.setattr(data, "load_market_data", lambda settings=None: fake_md)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.date_input[0].set_value(pd.Timestamp("2019-06-01").date()).run()
    at.date_input[1].set_value(pd.Timestamp("2019-12-31").date()).run()
    assert not at.exception
    assert len(at.warning) == 1
