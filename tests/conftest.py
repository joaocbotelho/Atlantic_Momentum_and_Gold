"""Made-up market data for the tests (no internet needed).

Every series grows at a known constant daily rate, so the right answers can
be worked out by hand.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from psi_top5 import constituents  # noqa: E402


def business_days(start="2014-12-01", end="2026-10-30"):
    return pd.bdate_range(start, end, name="Date")


def growth_series(index, daily_growth, start_value=10.0):
    steps = np.arange(len(index))
    return pd.Series(start_value * (1 + daily_growth) ** steps, index=index)


@pytest.fixture
def calendar():
    return business_days()


@pytest.fixture
def fake_stock_close(calendar):
    """All tickers ever in the PSI; each grows at its own small rate.
    BPI.LS stops on 2017-06-30 (delisted), GVOLT.LS and CEMG.LS have no data,
    CTT.LS starts in 2016 (too short a history for the 2016 and 2017 signal)."""
    tickers = constituents.all_tickers()
    data = {}
    for i, t in enumerate(tickers):
        s = growth_series(calendar, 0.0001 * (i + 1), start_value=5 + i)
        data[t] = s
    df = pd.DataFrame(data)
    df.loc[df.index > "2017-06-30", "BPI.LS"] = np.nan
    df["GVOLT.LS"] = np.nan
    df["CEMG.LS"] = np.nan
    df.loc[df.index < "2016-03-01", "CTT.LS"] = np.nan
    return df
