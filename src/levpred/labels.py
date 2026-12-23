"""슬롯별 라벨 생성 (계획서 4장).

- 슬롯: morning(전일 마감 후, 시가 진입) · preopen(09:00 ET, 시가 진입) · h10~h15(매 정시, 공개 5분 후 진입)
- 진입가: 진입 시각부터 5분 VWAP (= 그 시각에 시작하는 5분봉의 vwap)
- 청산가: 마감 5분 전부터 5분 VWAP (마감 직전 5분봉의 vwap). 조기 폐장일도 그날 마감 기준
- 마감 1시간 전 이후에 공개되는 장중 슬롯은 생략
- x  : 기초자산 진입→청산 수익률(%)
- r_e: 전일 마감 직전 5분봉 종가 대비 진입가 수익률(%)
- 상품 수익률 R = L_eff · x, L_eff = L(1+r_e)/(1+L·r_e)  (비용 차감 전)
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from levpred.config import Underlying
from levpred.data.alpaca_io import RAW
from levpred.data.calendar import ET, sessions

BAR = pd.Timedelta(minutes=5)
INTRADAY_HOURS = [10, 11, 12, 13, 14, 15]


def leff(L: float | np.ndarray, r_e_pct: float | np.ndarray):
    r = np.asarray(r_e_pct, dtype=float) / 100
    return L * (1 + r) / (1 + L * r)


def load_bars(sym: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(RAW / "bars5m" / sym / "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.dropna(subset=["vwap"]).drop_duplicates("timestamp").set_index("timestamp").sort_index()
    return df[["close", "vwap", "volume"]].astype(float)


def slot_schedule(start: str = "2016-01-01", end: str | None = None, complete_only: bool = True) -> pd.DataFrame:
    """거래일 × 슬롯별 공개·진입·청산·전일마감 기준 봉 시각(UTC).

    complete_only=True: 장이 끝난 거래일만(학습용). False: end 날짜까지 진행 중·미래 거래일 포함(실시간 예측용).
    """
    sch = sessions()
    sch = sch[sch.index >= pd.Timestamp(start).date()].dropna(subset=["prev_close"])
    if end is not None:
        sch = sch[sch.index <= pd.Timestamp(end).date()]
    if complete_only:
        sch = sch[sch["close"] <= pd.Timestamp.now(tz="UTC")]
    rows = []
    for day, r in sch.iterrows():
        exit_bar = r["close"] - BAR
        prev_bar = r["prev_close"] - BAR
        base = {"session": day, "exit_bar": exit_bar, "prev_bar": prev_bar, "early_close": r["early_close"]}
        rows.append({**base, "slot": "morning", "publish": r["prev_close"] + pd.Timedelta(minutes=30), "entry_bar": r["open"]})
        preopen = pd.Timestamp(f"{day} 09:00", tz=ET).tz_convert("UTC")
        rows.append({**base, "slot": "preopen", "publish": preopen, "entry_bar": r["open"]})
        for h in INTRADAY_HOURS:
            pub = pd.Timestamp(f"{day} {h:02d}:00", tz=ET).tz_convert("UTC")
            if pub > r["close"] - pd.Timedelta(hours=1):
                continue
            rows.append({**base, "slot": f"h{h}", "publish": pub, "entry_bar": pub + BAR})
    return pd.DataFrame(rows)


def price_path(bars: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """슬롯 일정에 진입 VWAP·청산 VWAP·전일 마감가를 붙인다. 해당 봉이 없으면 NaN."""
    out = sched.copy()
    out["entry_vwap"] = bars["vwap"].reindex(out["entry_bar"]).to_numpy()
    out["exit_vwap"] = bars["vwap"].reindex(out["exit_bar"]).to_numpy()
    out["prev_close"] = bars["close"].reindex(out["prev_bar"]).to_numpy()
    out["x_raw"] = (out["exit_vwap"] / out["entry_vwap"] - 1) * 100
    out["r_e_raw"] = (out["entry_vwap"] / out["prev_close"] - 1) * 100
    return out


def underlying_labels(u: Underlying, sched: pd.DataFrame) -> pd.DataFrame:
    """기초자산 라벨. 프록시가 있으면 프록시, 없으면(FANG+) 레버리지 상품을 역산."""
    if u.proxy:
        p = price_path(load_bars(u.proxy), sched)
        p["x"], p["r_e"], p["source"] = p["x_raw"], p["r_e_raw"], u.proxy
    else:
        sym, L = (u.bear, u.bear_lev) if u.bear else (u.bull, u.bull_lev)
        p = price_path(load_bars(sym), sched)
        p["r_e"] = p["r_e_raw"] / L                      # 상품 시가갭 = L × 기초자산 시가갭 (일일 재설정)
        p["x"] = p["x_raw"] / leff(L, p["r_e"])           # R = L_eff · x  →  x = R / L_eff
        p["source"] = f"{sym}/{L}"
    p["underlying"] = u.key
    cols = ["session", "slot", "underlying", "publish", "entry_bar", "exit_bar", "early_close", "source", "r_e", "x"]
    return p[cols]


def product_check(u: Underlying, labels: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """상품 실제 수익률 vs 식(L_eff·x) 비교 — 식이 맞는지 검증용."""
    out = []
    for sym, L in ((u.bull, u.bull_lev), (u.bear, u.bear_lev)):
        if not sym:
            continue
        p = price_path(load_bars(sym), sched)
        m = labels.merge(p[["session", "slot", "x_raw"]], on=["session", "slot"])
        m["R_formula"] = leff(L, m["r_e"]) * m["x"]
        m["R_actual"] = m["x_raw"]
        m["product"], m["lev"] = sym, L
        out.append(m[["session", "slot", "underlying", "product", "lev", "R_actual", "R_formula"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
