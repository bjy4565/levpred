r"""스윙 규칙 + 필터 검증 (포트폴리오 기준, 2020-04~). 필터는 미리 정한 것만, 한 번씩만 비교.

기본: RSI(2)<10 & 종가>200일선 → 다음 날 시가 진입, 5일선 위 종가 청산(최대 10일), 왕복 0.25%.
포트폴리오: 동시 최대 3종목, 1회 전략자금 10%, 상관 묶음당 1개, 같은 날 신호가 많으면 '우선순위' 순.
필터:
  M  시장 필터: 신호일 SPY 종가 > SPY 200일선 (시장 전체가 하락장이면 쉼)
  P  우선순위를 '가장 많이 떨어진 순(RSI 낮은 순)' 대신 우리 당일 모델의 morning 슬롯 상승확률 높은 순
     (그 확률은 진입일 기준 과거 데이터로만 학습된 검증 예측 → 시점 일치)
  2x 3배 대신 2배 상품
통과 기준: 성공률 ≥65%, 연수익 > 0, 최대낙폭 ≥ −15%, 2025~26 수익 > 0
실행: python scripts\exp_swing_filters.py
"""
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from backtest import CLUSTER
from exp_swing import rsi2, trades_for

from levpred.config import ROOT, load_universe

OUT = ROOT / "data" / "processed"
START = pd.Timestamp("2020-04-01")


def spy_trend():
    df = pd.read_parquet(ROOT / "data" / "raw" / "daily" / "SPY.parquet")
    df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_convert("America/New_York").dt.date
    s = df.set_index("date")["close"].astype(float)
    return (s > s.rolling(200).mean()).to_dict()


def model_p():
    f = sorted((OUT / "wf_cache" / "recency" / "nomacro").glob("*.parquet"))
    p = pd.concat(pd.read_parquet(x, columns=["session", "slot", "underlying", "p"]) for x in f)
    p = p[p["slot"] == "morning"]
    p["session"] = pd.to_datetime(p["session"]).dt.date
    return p.set_index(["session", "underlying"])["p"].to_dict()


def portfolio(t, prio, maxpos=3, size=0.10):
    t = t.copy()
    t["entry"], t["exit"] = pd.to_datetime(t["entry"]), pd.to_datetime(t["exit"])
    t = t.sort_values(["entry", prio], ascending=[True, prio == "rsi"]).reset_index(drop=True)
    openp, taken = [], []
    for _, r in t.iterrows():
        openp = [p for p in openp if p["exit"] >= r["entry"]]
        cl = CLUSTER.get(r["underlying"], r["underlying"])
        if len(openp) >= maxpos or cl in {CLUSTER.get(p["u"], p["u"]) for p in openp}:
            continue
        openp.append({"exit": r["exit"], "u": r["underlying"]})
        taken.append(r)
    k = pd.DataFrame(taken).sort_values("exit")
    eq = (1 + k["ret"] * size / 100).cumprod()
    yrs = (k["exit"].max() - START).days / 365.25
    rec = k[k["exit"] >= "2025-01-01"]
    yr = k.groupby(k["exit"].dt.year)["ret"].apply(lambda r: ((1 + r * size / 100).prod() - 1) * 100)
    return {"거래/년": len(k) / yrs, "성공률": (k["ret"] > 0).mean(), "거래당%": k["ret"].mean(),
            "연수익%": (eq.iloc[-1] ** (1 / yrs) - 1) * 100, "최대낙폭%": ((eq / eq.cummax()) - 1).min() * 100,
            "25-26수익%": ((1 + rec["ret"] * size / 100).prod() - 1) * 100,
            "25-26성공률": (rec["ret"] > 0).mean(), "연도별": {y: round(v, 1) for y, v in yr.items()}}


if __name__ == "__main__":
    uni = [u for u in load_universe() if u.proxy]
    trend, pm = spy_trend(), model_p()
    res = []
    for lev in [None, 2]:
        t = pd.DataFrame([x for u in uni for x in trades_for(u, lev=lev)])
        t = t[pd.to_datetime(t["entry"]) >= START].copy()
        t["mkt_ok"] = t["signal"].map(trend).fillna(False)
        t["p"] = [pm.get((e, u), np.nan) for e, u in zip(t["entry"], t["underlying"])]
        L = "3배" if lev is None else "2배"
        for name, sub, prio in [("기본(RSI 우선)", t, "rsi"),
                                ("+M 시장필터", t[t["mkt_ok"]], "rsi"),
                                ("+P 모델확률 우선", t.dropna(subset=["p"]), "p"),
                                ("+M+P", t[t["mkt_ok"]].dropna(subset=["p"]), "p"),
                                ("+M+P, 확률>0.5만", t[t["mkt_ok"] & (t["p"] > 0.5)], "p")]:
            r = portfolio(sub, prio)
            res.append({"상품": L, "규칙": name, **r})
    df = pd.DataFrame(res)
    df["통과"] = (df["성공률"] >= 0.65) & (df["연수익%"] > 0) & (df["최대낙폭%"] >= -15) & (df["25-26수익%"] > 0)
    pd.set_option("display.width", 250)
    print(df.drop(columns=["연도별"]).round(3).to_string(index=False))
    print()
    for _, r in df.iterrows():
        print(f"{r['상품']} {r['규칙']:<16} {r['연도별']}")
    df.to_csv(OUT / "swing_filters_report.csv", index=False, encoding="utf-8-sig")
