r"""비용 반영 모의 거래 (2020-04~). 합의한 매매 규칙을 과거 검증 예측에 그대로 적용.

신호 = 거시 제외 로지스틱(종목별) p, 시장 모델 = S&P500 방향 LightGBM p_mkt_lgb.
상품 수익률(%) = L_eff × x − 왕복 비용. L_eff = L(1+r_e)/(1+L·r_e) (검증 상관 0.975~1.000).

규칙 단계별로 쌓아 비교:
  A 확신 상위 5%(문턱값은 이전 분기 분포로만 결정)
  B + 비용 차감 기대수익 > 0
  C + 시장 모델 방향 일치(beta 부호 반영)
  D + 하루 최대 2종목, 상관 묶음당 1종목, 빠른 슬롯 우선, 같은 날 같은 기초자산 중복 금지
  E + 월 손실 한도 -6% (도달 시 그 달 중단)
포지션 1개 = 전략 자금 10%. 손절은 장중 경로 필요 → 다음 버전.
실행: python scripts\backtest.py [왕복비용%]
"""
import sys

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from levpred.config import ROOT, load_universe
from levpred.labels import leff

OUT = ROOT / "data" / "processed"
K = ["session", "slot", "underlying"]
SLOT_ORDER = ["morning", "preopen", "h10", "h11", "h12", "h13", "h14", "h15"]
CLUSTER = {"sp500": "us_big", "ndx100": "us_big", "tech": "us_big", "fang": "us_big",
           "energy": "energy", "oilgas": "energy", "ust7_10": "ust", "ust20": "ust"}
SIZE, COVER, MONTH_STOP = 0.10, 0.05, -6.0


def load(cost):
    p = pd.concat(pd.read_parquet(f) for f in sorted((OUT / "wf_cache" / "recency" / "nomacro").glob("*.parquet")))
    m = pd.concat(pd.read_parquet(f, columns=K + ["sigma_ref", "p_mkt_lgb"])
                  for f in sorted((OUT / "wf_cache" / "v2b").glob("*.parquet")))
    lab = pd.read_parquet(OUT / "labels.parquet", columns=K + ["r_e"])
    for t in (p, m, lab):
        t["session"] = pd.to_datetime(t["session"])
    d = p.merge(m, on=K, how="left").merge(lab, on=K, how="left")
    d["q"] = d["session"].dt.to_period("Q")
    d["x_spx"] = d.merge(d[d["underlying"] == "sp500"][["session", "slot", "x"]].rename(columns={"x": "xs"}),
                         on=["session", "slot"], how="left")["xs"].to_numpy()
    uni = {u.key: u for u in load_universe()}
    d["dir"] = np.where(d["p"] > 0.5, 1, -1)
    d["L"] = [(uni[u].bull_lev if s == 1 else (uni[u].bear_lev if uni[u].bear else np.nan))
              for u, s in zip(d["underlying"], d["dir"])]
    d["L"] = d["L"].astype(float)
    le = leff(d["L"].to_numpy(), d["r_e"].fillna(0).to_numpy())
    d["ret"] = le * d["x"] - cost                                   # 상품 실현 수익률(%)
    d["exp"] = np.abs(le) * (2 * d["p"] - 1).abs() * 0.798 * d["sigma_ref"] - cost   # 기대 순수익(%)
    d["win"] = d["ret"] > 0
    return d.dropna(subset=["L", "ret"]).reset_index(drop=True)


def honest_top(d):
    qs = sorted(d["q"].unique())
    parts = []
    for q in qs[1:]:
        past = d[d["q"] < q]
        thr = (past["p"] - 0.5).abs().quantile(1 - COVER)
        cur = d[d["q"] == q]
        beta = past.dropna(subset=["x_spx"]).groupby("underlying").apply(
            lambda g: np.cov(g["x"], g["x_spx"])[0, 1] / g["x_spx"].var(), include_groups=False)
        cur = cur[(cur["p"] - 0.5).abs() >= thr].copy()
        cur["beta"] = cur["underlying"].map(beta).fillna(1.0)
        parts.append(cur)
    return pd.concat(parts, ignore_index=True)


def pick_daily(d):
    d = d.assign(so=d["slot"].map(SLOT_ORDER.index), cl=d["underlying"].map(CLUSTER).fillna(d["underlying"]))
    d = d.sort_values(["session", "so", "exp"], ascending=[True, True, False])
    keep = []
    for _, g in d.groupby("session", sort=False):
        used, n = set(), 0
        for i, r in g.iterrows():
            if n >= 2:
                break
            if r["cl"] in used:
                continue
            used.add(r["cl"]); n += 1; keep.append(i)
    return d.loc[keep]


def month_stop(t):
    t = t.sort_values(["session"]).copy()
    t["m"] = t["session"].dt.to_period("M")
    ok = []
    for _, g in t.groupby("m"):
        cum = 0.0
        for i, r in g.iterrows():
            if cum <= MONTH_STOP:
                break
            ok.append(i); cum += SIZE * r["ret"]
    return t.loc[ok]


def summary(name, t, years):
    daily = t.groupby("session")["ret"].sum() * SIZE           # 전략 자금 대비 일 수익률(%)
    eq = (1 + daily / 100).cumprod()
    mdd = (eq / eq.cummax() - 1).min() * 100
    rec = t[t["session"] >= "2025-01-01"]
    req = (1 + rec.groupby("session")["ret"].sum() * SIZE / 100).prod() - 1
    return {"규칙": name, "거래/년": len(t) / years, "적중률": t["win"].mean(), "평균순수익%": t["ret"].mean(),
            "누적수익%": (eq.iloc[-1] - 1) * 100 if len(eq) else 0, "최대낙폭%": mdd,
            "25-26적중": rec["win"].mean(), "25-26수익%": req * 100}


if __name__ == "__main__":
    cost = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
    d = load(cost)
    a = honest_top(d)
    years = (a["session"].max() - a["session"].min()).days / 365.25
    b = a[a["exp"] > 0]
    c = b[np.sign(b["p_mkt_lgb"] - 0.5) * np.sign(b["beta"]) == b["dir"]]
    dd = pick_daily(c)
    e = month_stop(dd)
    rows = [summary(n, t, years) for n, t in
            [("A 상위5%", a), ("B +비용필터", b), ("C +시장일치", c), ("D +하루2종목", dd), ("E +월손실한도", e)]]
    pd.set_option("display.width", 200)
    print(f"왕복 비용 {cost}%  기간 {a['session'].min():%Y-%m}~{a['session'].max():%Y-%m} ({years:.1f}년)\n")
    print(pd.DataFrame(rows).set_index("규칙").round(3).to_string())
    e = e.assign(year=e["session"].dt.year)
    yr = e.groupby("year").apply(lambda g: pd.Series({
        "거래": len(g), "적중률": g["win"].mean(),
        "수익%": ((1 + g.groupby("session")["ret"].sum() * SIZE / 100).prod() - 1) * 100}), include_groups=False)
    print("\nE 연도별\n", yr.round(3).to_string())
    print("\nE 방향별\n", e.groupby("dir").agg(거래=("ret", "size"), 적중률=("win", "mean"), 평균=("ret", "mean")).round(3).to_string())
    print("\nE 기초자산 상위\n", e.groupby("underlying").agg(거래=("ret", "size"), 적중률=("win", "mean"), 평균=("ret", "mean"))
          .sort_values("거래", ascending=False).head(8).round(3).to_string())
    e.to_parquet(OUT / f"backtest_trades_{cost}.parquet", index=False)
