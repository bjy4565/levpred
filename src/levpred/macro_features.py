"""거시 변수 12개. 거래일 d 에는 '사용 가능일 ≤ d−1일' 관측만 사용(학습·실시간 공통)."""
from __future__ import annotations

import pandas as pd

from levpred.data.alpaca_io import RAW

SERIES = {"VIXCLS": "vix", "DGS10": "y10", "DGS2": "y2", "DTWEXBGS": "dxy", "DCOILWTICO": "oil"}
MACRO = ["vix", "vix_chg5", "vix_z60", "y10_chg1", "y10_chg5", "y2_chg1", "y2_chg5", "dxy_ret5", "dxy_ret20",
         "oil_ret5", "oil_ret20", "curve_2s10s"]


def _series(sid):
    df = pd.read_parquet(RAW / "macro" / f"fred_{sid}.parquet")
    df["available"] = pd.to_datetime(df["available"]).astype("datetime64[ns]")
    return df.sort_values("date")


def macro_table(session_dates) -> pd.DataFrame:
    sess = pd.DataFrame({"session": sorted(pd.to_datetime(pd.Series(list(session_dates))).unique())})
    sess["session"] = sess["session"].astype("datetime64[ns]")
    sess["cut"] = (sess["session"] - pd.Timedelta(days=1)).astype("datetime64[ns]")
    feats = []
    for sid, name in SERIES.items():
        s = _series(sid)
        v = s["value"]
        f = pd.DataFrame({"available": s["available"]})
        if name == "vix":
            f["vix"] = v
            f["vix_chg5"] = v - v.shift(5)
            f["vix_z60"] = (v - v.rolling(60).mean()) / v.rolling(60).std()
        elif name in ("y10", "y2"):
            f[name] = v
            f[f"{name}_chg1"] = v - v.shift(1)
            f[f"{name}_chg5"] = v - v.shift(5)
        else:
            f[f"{name}_ret5"] = (v / v.shift(5) - 1) * 100
            f[f"{name}_ret20"] = (v / v.shift(20) - 1) * 100
        f = f.sort_values("available")
        m = pd.merge_asof(sess.sort_values("cut"), f, left_on="cut", right_on="available", direction="backward")
        feats.append(m.drop(columns=["available", "cut"]).set_index("session"))
    macro = pd.concat(feats, axis=1)
    macro["curve_2s10s"] = macro["y10"] - macro["y2"]
    return macro[MACRO]
