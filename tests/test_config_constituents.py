import pytest

from psi_top5 import constituents
from psi_top5.config import Settings


def test_default_weights_match_the_rule():
    s = Settings()
    assert s.equity_weight == pytest.approx(0.85)
    assert s.stock_weight == pytest.approx(0.17)
    assert s.data_start == "2014-12-01"


@pytest.mark.parametrize("kwargs", [
    {"n_stocks": 0}, {"gold_weight": 1.0}, {"gold_weight": -0.1},
    {"transaction_cost": 0.2}, {"start_year": 2010}, {"end_date": "2016-06-30"},
])
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs).validate()


def test_every_year_has_enough_members_and_no_duplicates():
    for year, tickers in constituents.CONSTITUENTS.items():
        assert len(tickers) >= 15, year
        assert len(set(tickers)) == len(tickers), year
        assert all(t.endswith(".LS") for t in tickers)


def test_every_year_has_a_source_and_every_ticker_a_name():
    assert set(constituents.SOURCES) == set(constituents.CONSTITUENTS)
    assert set(constituents.all_tickers()) <= set(constituents.COMPANY_NAMES)


def test_members_unknown_year():
    with pytest.raises(KeyError):
        constituents.members(2012)
