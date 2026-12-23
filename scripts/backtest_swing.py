r"""스윙 전략 백테스트 — 실시간 기록과 같은 판단 함수(levpred.swing.decide)로 하루씩 재생.

판단 가격 = 마감 lead분 전 5분봉 종가 × 전일 조정계수 (실시간과 동일). 체결 = 당일 종가.
상품 수익률 = 보유 기간 기초자산 일간 수익률 × 레버리지 복리 − 왕복 비용.
실행: python scripts\backtest_swing.py [lead분=50]
"""
import sys

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from exp_swing import near_close_prices

from levpred.config import ROOT
from levpred.swing import COST, SIZE, decide, indicators, prev_stats, universe

START = pd.Timestamp("2020-04-01").date()


def load(u, lead):
    df = pd.read_parquet(ROOT / "data" / "raw" / "daily" / f"{u.proxy}.parquet")
    df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_convert("America/New_York").dt.date
    c = df.set_index("date")["close"].astype(float)
    nc, rc = near_close_prices(u.proxy, lead)
    nc, rc = nc.reindex(c.index), rc.reindex(c.index)
    factor_prev = (c / rc).shift(1)                 # 전일 조정계수(조정 종가 / 분할조정 종가)
    return c, (nc * factor_prev)


def simulate(lead=50):
    uni = universe()
    data = {u.key: load(u, lead) for u in uni}
    lev = {u.key: u.bull_lev for u in uni}
    days = sorted(set().union(*[set(c.index) for c, _ in data.values()]))
    days = [d for d in days if d >= START]
    pos, trades = [], []
    for d in days:
        rows = []
        for k, (c, p) in data.items():
            if d not in c.index or np.isnan(p.get(d, np.nan)):
                continue
            hist = c[c.index < d].to_numpy()
            if len(hist) < 200:
                continue
            ind = indicators(prev_stats(hist), float(p[d]))
            rows.append({"underlying": k, "p": float(p[d]), **ind})
        table = pd.DataFrame(rows, columns=["underlying", "p", "rsi", "sma200", "sma5"])
        held_days = {}
        for x in pos:
            c = data[x["underlying"]][0]
            held_days[x["underlying"]] = int(((c.index > x["entry_session"]) & (c.index <= d)).sum())
        sells, buys = decide(table, pos, held_days)
        for s in sells:
            x = next(q for q in pos if q["underlying"] == s)
            c = data[s][0]
            seg = c[(c.index >= x["entry_session"]) & (c.index <= d)].to_numpy()
            r = np.prod(1 + lev[s] * (seg[1:] / seg[:-1] - 1)) - 1
            trades.append({"underlying": s, "entry": x["entry_session"], "exit": d, "days": len(seg) - 1,
                           "ret": r * 100 - COST})
            pos.remove(x)
        for b in buys:
            pos.append({"underlying": b["underlying"], "entry_session": d})
    return pd.DataFrame(trades)


def stats(t):
    t = t.sort_values("exit")
    eq = (1 + t["ret"] * SIZE / 100).cumprod()
    ex = pd.to_datetime(t["exit"])
    yrs = (ex.max() - pd.Timestamp(START)).days / 365.25
    rec = t[ex >= "2025-01-01"]
    yr = t.groupby(ex.dt.year)["ret"].apply(lambda r: round(((1 + r * SIZE / 100).prod() - 1) * 100, 1)).to_dict()
    return {"거래/년": round(len(t) / yrs, 1), "성공률": round((t["ret"] > 0).mean(), 3), "거래당%": round(t["ret"].mean(), 3),
            "연수익%": round((eq.iloc[-1] ** (1 / yrs) - 1) * 100, 2), "최대낙폭%": round(((eq / eq.cummax()) - 1).min() * 100, 1),
            "25-26수익%": round(((1 + rec["ret"] * SIZE / 100).prod() - 1) * 100, 1), "연도별": yr}


if __name__ == "__main__":
    lead = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    t = simulate(lead)
    print(f"판단: 마감 {lead}분 전 가격 → 마감 직전 체결")
    print(stats(t))
    t.to_parquet(ROOT / "data" / "processed" / f"swing_bt_{lead}.parquet", index=False)
