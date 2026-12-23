"""스윙(반등까지 보유) 전략 — 판단 로직 하나를 백테스트와 실시간 기록이 같이 쓴다.

규칙(2008년 공개 RSI(2) 규칙 + 마감 직전 체결):
  매수: 장 마감 N분 전 가격 p로 계산한 RSI(2) < 10 그리고 p > 200일선  → 마감 직전 매수
  매도: 보유 중 p > 5일선 이면 마감 직전 매도, 최대 10거래일
  포트폴리오: 동시 최대 3종목, 상관 묶음당 1개, 같은 날 후보가 많으면 RSI 낮은 순.
            오늘 매도하는 종목도 오늘은 자리를 차지(보수적), 같은 종목 당일 재매수 금지.
가격: 일봉(배당·분할 조정) 종가 이력 + 오늘 p(5분봉, 분할만 조정) × 전일 조정계수.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from levpred.config import load_universe

RSI_THR, MAXH, MAXPOS, SIZE, COST = 10.0, 10, 3, 0.10, 0.25
CLUSTER = {"sp500": "us_big", "ndx100": "us_big", "tech": "us_big", "fang": "us_big",
           "energy": "energy", "oilgas": "energy", "ust7_10": "ust", "ust20": "ust"}


def universe():
    return [u for u in load_universe() if u.proxy]


def prev_stats(closes: np.ndarray) -> dict:
    """전 거래일까지의 조정 종가 배열 → 오늘 판단에 필요한 누적값."""
    d = np.diff(closes, prepend=np.nan)
    au = pd.Series(np.clip(d, 0, None)).ewm(alpha=0.5, adjust=False).mean().to_numpy()
    ad = pd.Series(np.clip(-d, 0, None)).ewm(alpha=0.5, adjust=False).mean().to_numpy()
    return {"c": closes[-1], "au": au[-1], "ad": ad[-1],
            "s199": closes[-199:].sum() if len(closes) >= 199 else math.nan,
            "s4": closes[-4:].sum() if len(closes) >= 4 else math.nan}


def indicators(st: dict, p: float) -> dict:
    dd = p - st["c"]
    up, dn = 0.5 * st["au"] + 0.5 * max(dd, 0), 0.5 * st["ad"] + 0.5 * max(-dd, 0)
    rsi = 100 - 100 / (1 + up / dn) if dn > 0 else 100.0
    return {"rsi": rsi, "sma200": (st["s199"] + p) / 200, "sma5": (st["s4"] + p) / 5}


def decide(table: pd.DataFrame, positions: list[dict], held_days: dict) -> tuple[list[str], list[dict]]:
    """table: underlying, p, rsi, sma200, sma5. positions: [{underlying, entry_session}]. held_days: underlying→보유 거래일 수.
    반환: (오늘 매도할 기초자산들, 오늘 매수할 후보 행들)."""
    t = table.set_index("underlying")
    sells = []
    for pos in positions:
        u = pos["underlying"]
        if u not in t.index or np.isnan(t.at[u, "p"]):
            if held_days.get(u, 0) >= MAXH:
                sells.append(u)
            continue
        if t.at[u, "p"] > t.at[u, "sma5"] or held_days.get(u, 0) >= MAXH:
            sells.append(u)
    held = {p["underlying"] for p in positions}
    used = {CLUSTER.get(u, u) for u in held}
    room = MAXPOS - len(positions)
    cand = t[(t["rsi"] < RSI_THR) & (t["p"] > t["sma200"])].sort_values("rsi")
    buys = []
    for u, r in cand.iterrows():
        cl = CLUSTER.get(u, u)
        if room <= 0:
            break
        if u in held or cl in used:
            continue
        used.add(cl)
        room -= 1
        buys.append({"underlying": u, "rsi": round(float(r["rsi"]), 2), "p": float(r["p"])})
    return sells, buys
