r"""스윙 모의 기록 대조: swing_log.jsonl 의 매수·매도를 실제 종가로 채점.

체결 가정: 판단한 날 종가. 상품 수익률 = 보유 기간 기초자산 일간 수익률 × 레버리지 복리 − 왕복 비용.
출력: data/live/swing_results.csv (매번 다시 계산)
실행: python scripts\reconcile_swing.py [--sim]
"""
import json
import sys

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from levpred.config import ROOT
from levpred.live import LIVE
from levpred.swing import COST, SIZE, universe


def closes(sym):
    df = pd.read_parquet(ROOT / "data" / "raw" / "daily" / f"{sym}.parquet")
    df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_convert("America/New_York").dt.date
    return df.set_index("date")["close"].astype(float)


if __name__ == "__main__":
    sim = "--sim" in sys.argv
    path = LIVE / f"{'sim_' if sim else ''}swing_log.jsonl"
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        print("스윙 기록 없음")
        sys.exit(0)
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
    uni = {u.key: u for u in universe()}
    open_, rows = {}, []
    for r in recs:
        d = pd.Timestamp(r["session"]).date()
        for s in r["sells"]:
            if s in open_:
                rows.append({"underlying": s, "product": uni[s].bull, "entry": open_.pop(s), "exit": d})
        for b in r["buys"]:
            open_.setdefault(b["underlying"], d)
    for u, e in open_.items():
        rows.append({"underlying": u, "product": uni[u].bull, "entry": e, "exit": None})
    if not rows:
        pd.DataFrame(columns=["underlying", "product", "entry", "exit", "status", "days", "ret"]).to_csv(
            LIVE / f"{'sim_' if sim else ''}swing_results.csv", index=False, encoding="utf-8-sig")
        print(f"스윙 판단 {len(recs)}회, 매수·매도 없음")
        sys.exit(0)
    out = []
    for x in rows:
        c = closes(uni[x["underlying"]].proxy)
        end = x["exit"] or c.index.max()
        seg = c[(c.index >= x["entry"]) & (c.index <= end)].to_numpy()
        if len(seg) < 1 or c.index.max() < x["entry"]:
            out.append({**x, "status": "결과 대기", "ret": np.nan})
            continue
        r = (np.prod(1 + uni[x["underlying"]].bull_lev * (seg[1:] / seg[:-1] - 1)) - 1) * 100
        out.append({**x, "status": "청산" if x["exit"] else "보유 중(평가)", "days": len(seg) - 1,
                    "ret": r - COST if x["exit"] else r})
    t = pd.DataFrame(out)
    t.to_csv(LIVE / f"{'sim_' if sim else ''}swing_results.csv", index=False, encoding="utf-8-sig")
    done = t[t["status"] == "청산"]
    if len(done):
        cum = ((1 + done["ret"] * SIZE / 100).prod() - 1) * 100
        print(f"스윙 청산 {len(done)}건: 성공률 {(done['ret'] > 0).mean():.1%}, 거래당 {done['ret'].mean():+.2f}%, "
              f"전략자금 누적 {cum:+.2f}%")
    for _, r in t[t["status"] != "청산"].iterrows():
        v = "" if np.isnan(r["ret"]) else f" {r['ret']:+.2f}%"
        print(f"  {r['status']}: {r['product']} {r['entry']} 매수{v}")
