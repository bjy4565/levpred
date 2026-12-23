r"""지금 공개된 슬롯 예측 → 판정 → 기록(data/live/predictions.jsonl) → 화면 출력.

실행:  python scripts\predict_now.py                 (실시간: 저장본 + Alpaca 최근 봉)
재현:  python scripts\predict_now.py --at "2025-04-08 10:00" --slot h10 --sim
       (--sim: 과거 시각으로 재현, 인터넷 수집 없음, 기록에 simulated 표시, 하루 한도 계산에서 제외)
"""
import argparse
import json
import sys
from datetime import datetime, timezone

import pandas as pd

import _bootstrap  # noqa: F401

from levpred.features import DELAY
from levpred.live import LOG, SIM_LOG, append_log, decide, kst, make_bar_source, pick_slot, predict, todays_buys

KOR = {"sp500": "S&P500", "ndx100": "나스닥100", "r2000": "러셀2000", "semi": "반도체", "tech": "기술주", "fang": "FANG+",
       "fin": "금융", "biotech": "바이오", "health": "헬스케어", "indu": "산업재", "defense": "방산", "reit": "리츠",
       "discr": "임의소비재", "energy": "에너지", "oilgas": "석유가스", "goldmin": "금광", "util": "유틸리티",
       "homebld": "주택건설", "ust7_10": "미국채7-10년", "ust20": "미국채20년", "korea": "한국", "china": "중국",
       "em": "신흥국", "europe": "유럽", "india": "인도"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--at", help="ET 시각(재현용), 예: '2025-04-08 10:00'")
    ap.add_argument("--slot")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--auto", action="store_true", help="자동 실행: 이미 기록한 슬롯이면 건너뜀")
    a = ap.parse_args()
    now = pd.Timestamp(a.at, tz="America/New_York").tz_convert("UTC") if a.at else pd.Timestamp.now(tz="UTC")
    try:
        row = pick_slot(now, a.slot)
    except RuntimeError as e:
        print(f"[알림] {e}")
        sys.exit(0)
    if a.auto and not a.sim and LOG.exists():
        done = {(json.loads(x)["session"], json.loads(x)["slot"]) for x in LOG.read_text(encoding="utf-8").splitlines() if x}
        if (str(row["session"]), row["slot"]) in done:
            print(f"[알림] {row['session']} {row['slot']} 이미 기록됨 — 건너뜀")
            sys.exit(0)
    cutoff = row["publish"] - DELAY
    late = (now - row["publish"]).total_seconds() / 60
    get = make_bar_source(cutoff, fetch=not a.sim)
    f, meta = predict(row, get)
    prior = [] if a.sim else todays_buys(row["session"])
    d = decide(f, meta, row, prior)
    t = d.pop("table")

    rec = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "session": str(row["session"]),
           "slot": row["slot"], "publish": row["publish"].isoformat(), "entry_bar": row["entry_bar"].isoformat(),
           "exit_bar": row["exit_bar"].isoformat(), "model_hash": meta["model_hash"], "simulated": bool(a.sim),
           "late_min": round(late, 1), "decision": d,
           "preds": [{"u": r["underlying"], "p": round(float(r["p"]), 4), "exp": round(float(r["exp"]), 3)}
                     for _, r in t.iterrows()]}
    rec = append_log(rec, SIM_LOG if a.sim else None)

    print("=" * 60)
    print(f" 거래일 {row['session']}  슬롯 {row['slot']}  (공개 {kst(row['publish'])} KST)")
    print(f" 진입 {kst(row['entry_bar'])}~ 5분 VWAP  /  청산 {kst(row['exit_bar'])}~ 마지막 5분")
    if late > 30 and row["slot"] not in ("morning", "preopen"):   # 개장 전 슬롯은 진입 전이면 늦어도 무방
        print(f" [주의] 공개 후 {late:.0f}분 지나서 실행됨")
    print(f" 시장 방향 확률 {d['p_mkt']:.2f}  |  변동성 {d['vol']:.2f} ({'충족' if d['vol_ok'] else '미달'})")
    print("-" * 60)
    if d["buys"]:
        for b in d["buys"]:
            print(f" ▶ 매수  {b['product']} ({KOR[b['underlying']]} {b['lev']:.0f}배)  상승확률 {b['p']:.2f}  "
                  f"기대 순수익 {b['exp_net_pct']:+.2f}%  손절 상품 {b['stop_product_pct']:.1f}%")
    else:
        print(" ■ 관망  —  " + ("; ".join(d["reason"]) or "조건 미충족"))
    print("-" * 60)
    top = t.sort_values("p", ascending=False).head(5)
    print(" 참고: 상승확률 상위 5  " + ", ".join(f"{KOR[u]} {p:.2f}" for u, p in zip(top["underlying"], top["p"])))
    print(f" 기록 해시 {rec['hash'][:12]}  모델 {meta['model_hash']}  {'(재현)' if a.sim else ''}")
    print("=" * 60)
