r"""스윙 전략 — 장 마감 30분 전쯤 실행: 보유 종목 매도 여부 + 신규 매수 후보 판단 → 기록(모의). 주문은 내지 않음.

실행:  python scripts\swing_now.py --auto          (작업 스케줄러: 판단 시간대가 아니면 조용히 종료)
재현:  python scripts\swing_now.py --at "2026-11-23 15:30" --sim
기록:  data/live/swing_log.jsonl (해시 체인), 보유 상태 data/live/swing_positions.json
"""
import argparse
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from levpred.config import ROOT
from levpred.data.calendar import sessions
from levpred.labels import BAR, load_bars
from levpred.live import LIVE, append_log, kst, make_bar_source
from levpred.swing import COST, MAXH, decide, indicators, prev_stats, universe

DELAY = pd.Timedelta(minutes=20)      # 무료 데이터 지연(보수적)
KOR = {"sp500": "S&P500", "ndx100": "나스닥100", "r2000": "러셀2000", "semi": "반도체", "tech": "기술주",
       "fin": "금융", "biotech": "바이오", "health": "헬스케어", "indu": "산업재", "defense": "방산", "reit": "리츠",
       "discr": "임의소비재", "energy": "에너지", "oilgas": "석유가스", "goldmin": "금광", "util": "유틸리티",
       "homebld": "주택건설", "ust7_10": "미국채7-10년", "ust20": "미국채20년", "korea": "한국", "china": "중국",
       "em": "신흥국", "europe": "유럽", "india": "인도"}


def files(sim):
    pre = "sim_" if sim else ""
    return LIVE / f"{pre}swing_log.jsonl", LIVE / f"{pre}swing_positions.json"


def daily_adj(sym, before):
    df = pd.read_parquet(ROOT / "data" / "raw" / "daily" / f"{sym}.parquet")
    df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_convert("America/New_York").dt.date
    c = df.set_index("date")["close"].astype(float)
    return c[c.index < before]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--at")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--auto", action="store_true")
    a = ap.parse_args()
    now = pd.Timestamp(a.at, tz="America/New_York").tz_convert("UTC") if a.at else pd.Timestamp.now(tz="UTC")
    sch = sessions()
    today = now.tz_convert("America/New_York").date()
    if today not in sch.index:
        print("[알림] 오늘은 미국 휴장일")
        sys.exit(0)
    close = sch.at[today, "close"]
    if not (close - pd.Timedelta(minutes=70) <= now <= close - pd.Timedelta(minutes=10)):
        print(f"[알림] 스윙 판단 시간대 아님 (마감 70~10분 전, 오늘 마감 {kst(close)} KST)")
        sys.exit(0)
    log_path, pos_path = files(a.sim)
    if a.auto and log_path.exists() and any(json.loads(x)["session"] == str(today)
                                            for x in log_path.read_text(encoding="utf-8").splitlines() if x):
        print(f"[알림] {today} 이미 판단함 — 건너뜀")
        sys.exit(0)

    cutoff = now - DELAY
    get = make_bar_source(cutoff, fetch=not a.sim)
    prev = sch.index[sch.index.get_loc(today) - 1]
    prev_close_bar = pd.Timestamp(sch.at[prev, "close"]) - BAR
    rows, uni = [], universe()
    for u in uni:
        b = get(u.proxy)
        tb = b[(b.index >= sch.at[today, "open"])]
        hist = daily_adj(u.proxy, today)
        allb = load_bars(u.proxy)
        if tb.empty or len(hist) < 200 or prev_close_bar not in allb.index or hist.index[-1] != prev:
            continue
        factor = hist.iloc[-1] / allb.at[prev_close_bar, "close"]
        p = float(tb["close"].iloc[-1] * factor)
        rows.append({"underlying": u.key, "p": p, "asof": tb.index[-1].isoformat(), **indicators(prev_stats(hist.to_numpy()), p)})
    table = pd.DataFrame(rows, columns=["underlying", "p", "asof", "rsi", "sma200", "sma5"])

    positions = json.loads(pos_path.read_text(encoding="utf-8")) if pos_path.exists() else []
    held = {x["underlying"]: int(((sch.index > pd.Timestamp(x["entry_session"]).date()) & (sch.index <= today)).sum())
            for x in positions}
    sells, buys = decide(table, positions, held)
    lev = {u.key: (u.bull, u.bull_lev) for u in uni}
    new_pos = [x for x in positions if x["underlying"] not in sells] + \
              [{"underlying": b["underlying"], "entry_session": str(today)} for b in buys]

    rec = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "session": str(today),
           "simulated": bool(a.sim), "close": close.isoformat(), "cutoff": cutoff.isoformat(),
           "sells": sells, "buys": buys, "positions_after": new_pos, "n_priced": len(table),
           "table": [{"u": r["underlying"], "rsi": round(r["rsi"], 2), "p": round(r["p"], 4)} for _, r in table.iterrows()]}
    rec = append_log(rec, log_path)
    pos_path.write_text(json.dumps(new_pos, ensure_ascii=False, indent=1), encoding="utf-8")

    print("=" * 60)
    print(f" 스윙 판단  거래일 {today}  (마감 {kst(close)} KST, 가격 기준 {kst(cutoff)} 무렵)")
    print("-" * 60)
    for s in sells:
        x = next(q for q in positions if q["underlying"] == s)
        why = "보유 한도 10일" if held.get(s, 0) >= MAXH else "반등 확인(5일선 위)"
        print(f" ▼ 매도  {lev[s][0]} ({KOR[s]})  {x['entry_session']} 매수분, {held.get(s, 0)}일 보유 — {why}")
    for b in buys:
        print(f" ▲ 매수  {lev[b['underlying']][0]} ({KOR[b['underlying']]} {lev[b['underlying']][1]:.0f}배)  RSI(2) {b['rsi']:.1f}")
    keep = [x for x in new_pos if x["underlying"] not in [b["underlying"] for b in buys]]
    for x in keep:
        print(f" ■ 보유 유지  {lev[x['underlying']][0]} ({KOR[x['underlying']]})  {x['entry_session']} 매수, {held.get(x['underlying'], 0)}일째")
    if not (sells or buys or keep):
        print(" ■ 신호 없음 — 보유 종목 없음")
    print(f" ※ 체결 기준: 오늘 마감 직전 (모의 기록, 주문 없음)   비용 가정 왕복 {COST}%")
    lo = table.sort_values("rsi").head(3)
    print(" 참고: RSI(2) 낮은 순  " + ", ".join(f"{KOR[u]} {r:.1f}" for u, r in zip(lo["underlying"], lo["rsi"])))
    if len(table) < len(uni) * 0.8:
        print(f" [주의] 가격 계산된 종목 {len(table)}/{len(uni)} — 일봉 데이터가 최신이 아닐 수 있음 (run_daily_update.bat 확인)")
    print(f" 기록 해시 {rec['hash'][:12]}  {'(재현)' if a.sim else ''}")
    print("=" * 60)
