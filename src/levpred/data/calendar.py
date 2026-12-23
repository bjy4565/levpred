"""NYSE 거래일 달력(휴장·조기폐장·서머타임 반영). 시각은 모두 UTC."""
from __future__ import annotations

from functools import lru_cache

import exchange_calendars as xcals
import pandas as pd

ET = "America/New_York"


@lru_cache(maxsize=1)
def sessions(start: str = "2016-01-01", end: str | None = None) -> pd.DataFrame:
    """index=거래일(date), columns: open, close (UTC Timestamp), early_close(bool), prev_close."""
    end = end or (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=370)).strftime("%Y-%m-%d")
    cal = xcals.get_calendar("XNYS", start=start, end=end)
    sch = cal.schedule[["open", "close"]].copy()
    sch.index = pd.Index(sch.index.date, name="session")
    local_close = sch["close"].dt.tz_convert(ET)
    sch["early_close"] = local_close.dt.hour < 16
    sch["prev_close"] = sch["close"].shift(1)
    return sch
