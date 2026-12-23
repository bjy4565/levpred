import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from levpred.labels import leff, price_path  # noqa: E402


def test_leff_formula_matches_daily_reset_product():
    # 기초자산: 전일 100 → 진입 103(r_e=+3%) → 청산 105. 3배 상품: 전일 100 → 109 → 115
    L, r_e = 3, 3.0
    x = (105 / 103 - 1) * 100
    product_R = (115 / 109 - 1) * 100
    assert np.isclose(leff(L, r_e) * x, product_R)
    assert np.isclose(leff(3, 3.0), 2.835, atol=1e-3)
    assert np.isclose(leff(-3, 3.0), -3.396, atol=1e-3)


def test_price_path_uses_bar_vwaps_and_marks_missing():
    t = pd.Timestamp("2024-03-01 14:30", tz="UTC")
    bars = pd.DataFrame({"close": [100.0, 0, 0], "vwap": [99.0, 101.0, 102.0], "volume": [1, 1, 1]},
                        index=[t - pd.Timedelta(days=1), t, t + pd.Timedelta(hours=6)])
    sched = pd.DataFrame({"entry_bar": [t, t + pd.Timedelta(minutes=5)],
                          "exit_bar": [t + pd.Timedelta(hours=6)] * 2,
                          "prev_bar": [t - pd.Timedelta(days=1)] * 2})
    p = price_path(bars, sched)
    assert np.isclose(p.loc[0, "x_raw"], (102 / 101 - 1) * 100)
    assert np.isclose(p.loc[0, "r_e_raw"], 1.0)
    assert np.isnan(p.loc[1, "x_raw"])  # 진입 봉이 없으면 NaN
