"""누수 테스트: 컷오프(공개 − 15분) 이후 데이터를 바꿔도 변수가 그대로여야 한다."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from levpred.features import slot_features  # noqa: E402


def make_world(seed=0):
    days = pd.bdate_range("2024-01-02", periods=30)
    sch = pd.DataFrame({"open": [pd.Timestamp(f"{d.date()} 14:30", tz="UTC") for d in days],
                        "close": [pd.Timestamp(f"{d.date()} 21:00", tz="UTC") for d in days]},
                       index=pd.Index([d.date() for d in days], name="session"))
    rng = np.random.default_rng(seed)
    ts = []
    for d in days:  # 장전 08:00~14:30 UTC 일부 + 정규장
        ts += list(pd.date_range(f"{d.date()} 12:00", f"{d.date()} 20:55", freq="5min", tz="UTC"))
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(ts))))
    bars = pd.DataFrame({"close": px, "vwap": px, "volume": rng.integers(100, 1000, len(ts)).astype(float)},
                        index=pd.DatetimeIndex(ts))
    last = days[-1].date()
    sched = pd.DataFrame({
        "session": [last] * 3, "slot": ["preopen", "h11", "h14"],
        "publish": [pd.Timestamp(f"{last} 14:00", tz="UTC"), pd.Timestamp(f"{last} 16:00", tz="UTC"),
                    pd.Timestamp(f"{last} 19:00", tz="UTC")],
        "entry_bar": [pd.Timestamp(f"{last} 14:30", tz="UTC"), pd.Timestamp(f"{last} 16:05", tz="UTC"),
                      pd.Timestamp(f"{last} 19:05", tz="UTC")],
        "exit_bar": [pd.Timestamp(f"{last} 20:55", tz="UTC")] * 3})
    return bars, sched, sch


def test_features_ignore_data_after_cutoff():
    bars, sched, sch = make_world()
    base = slot_features(bars, sched, sch)
    for i, pub in enumerate(sched["publish"]):
        cutoff = pub - pd.Timedelta(minutes=15)
        tampered = bars.copy()
        after = tampered.index + pd.Timedelta(minutes=5) > cutoff
        tampered.loc[after, ["close", "vwap"]] *= 3.0
        tampered.loc[after, "volume"] *= 50
        f = slot_features(tampered, sched, sch)
        pd.testing.assert_series_equal(base.iloc[i], f.iloc[i], check_names=False)


def test_intraday_features_present_only_after_open():
    bars, sched, sch = make_world()
    f = slot_features(bars, sched, sch)
    assert np.isnan(f.loc[0, "ret_since_open"])      # 개장 전 슬롯
    assert not np.isnan(f.loc[1, "ret_since_open"])  # 장중 슬롯
    assert not np.isnan(f.loc[2, "first30"])
