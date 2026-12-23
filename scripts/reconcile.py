r"""장 마감 후 대조: 기록된 예측(predictions.jsonl)을 실제 결과(labels.parquet)와 맞춰 성적표 생성.

- 먼저 해시 체인 검증(기록이 사후에 바뀌지 않았는지)
- 매수 신호: 상품 실현 순수익 = L_eff × x − 비용, 손절(기초자산 −3%) 반영
- 전체 예측: 25종 방향 적중률(참고)
출력: data/live/results_trades.csv, results_all.csv (매번 다시 계산하는 파생 파일)
실행: python scripts\reconcile.py [--sim]
"""
import json
import sys

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from backtest_v2 import add_paths, apply_stop

from levpred.config import ROOT
from levpred.live import LIVE, LOG, SIM_LOG, verify_log

if __name__ == "__main__":
    path = SIM_LOG if "--sim" in sys.argv else LOG
    pre = "sim_" if path == SIM_LOG else ""
    TRADE_COLS = ["session", "slot", "underlying", "product", "L", "p", "exp_net_pct", "x", "ret", "win"]
    if path == LOG:
        ok, n = verify_log()
        print(f"기록 무결성: {'정상' if ok else f'손상 (줄 {n + 1})'}, 기록 {n}건")
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        print("기록 없음")
        sys.exit(0)
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    lab = pd.read_parquet(ROOT / "data" / "processed" / "labels.parquet",
                          columns=["session", "slot", "underlying", "x", "r_e"])
    lab["session"] = lab["session"].astype(str)

    seen, trades, allp = set(), [], []
    for r in recs:
        key = (r["session"], r["slot"])
        if key in seen:          # 같은 슬롯 재실행은 첫 기록만 채점
            continue
        seen.add(key)
        for b in r["decision"]["buys"]:
            trades.append({"session": r["session"], "slot": r["slot"], **b, "cost": r.get("cost", 0.25)})
        for p in r["preds"]:
            allp.append({"session": r["session"], "slot": r["slot"], "underlying": p["u"], "p": p["p"]})

    allp = pd.DataFrame(allp).merge(lab, on=["session", "slot", "underlying"], how="left")
    done = allp.dropna(subset=["x"])
    if len(done):
        done = done.assign(hit=(done["p"] > 0.5) == (done["x"] > 0))
        print(f"전체 예측 방향 적중: {done['hit'].mean():.1%} ({len(done)}개, {done['session'].nunique()}거래일)")
        done.to_csv(LIVE / f"{pre}results_all.csv", index=False, encoding="utf-8-sig")
    print(f"결과 대기 중인 예측: {allp['x'].isna().sum()}개")

    if not trades:
        pd.DataFrame(columns=TRADE_COLS).to_csv(LIVE / f"{pre}results_trades.csv", index=False, encoding="utf-8-sig")
        print("매수 신호 없음")
        sys.exit(0)
    t = pd.DataFrame(trades).merge(lab, on=["session", "slot", "underlying"], how="left")
    pending = t["x"].isna().sum()
    t = t.dropna(subset=["x"]).rename(columns={"lev": "L"})
    if len(t):
        from levpred.labels import leff
        t["session"] = pd.to_datetime(t["session"])
        t["ret"] = leff(t["L"].to_numpy(float), t["r_e"].fillna(0).to_numpy(float)) * t["x"] - t["cost"]
        t = apply_stop(add_paths(t), 3.0, 0.25).drop(columns=["path", "entry_bar", "exit_bar"])
        cum = ((1 + t.groupby("session")["ret"].sum() * 0.10 / 100).prod() - 1) * 100
        print(f"매수 신호 {len(t)}건: 적중(비용 후) {t['win'].mean():.1%}, 거래당 {t['ret'].mean():+.2f}%, "
              f"전략자금 누적 {cum:+.2f}%")
        t.to_csv(LIVE / f"{pre}results_trades.csv", index=False, encoding="utf-8-sig")
    if pending:
        print(f"결과 대기 중인 매수 신호: {pending}건")
