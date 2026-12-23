r"""모의 거래 2차: 상승형만 + 손절 + 시장 상황 필터 + 종목 선별. 모든 기준은 그 시점 이전 데이터로만 결정.

손절: 진입 후 5분봉 종가 기준 기초자산이 −S% 하락하면 그 봉 종가 −0.05%(미끄러짐)에 청산.
      (fang은 FNGD 역방향 경로 사용)
상황 필터: 전일 기준 S&P500 20일 변동성이 '이전 분기들 분포'의 상위 q 이상일 때만 거래.
종목 선별: 이전 분기들까지의 거래 결과에서 거래당 평균 순수익 > 0 이고 표본 ≥ 10인 기초자산만.
실행: python scripts\backtest_v2.py
"""
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from backtest import SIZE, honest_top, load, month_stop, pick_daily, summary

from levpred.config import ROOT, load_universe
from levpred.labels import leff, load_bars

OUT = ROOT / "data" / "processed"
SLIP = 0.05


def candidates(cost):
    d = load(cost)
    a = honest_top(d)
    years = (a["session"].max() - a["session"].min()).days / 365.25
    c = a[(a["exp"] > 0) & (np.sign(a["p_mkt_lgb"] - 0.5) * np.sign(a["beta"]) == a["dir"]) & (a["dir"] == 1)].copy()
    return c, years


def add_paths(c):
    """각 후보의 진입~청산 구간 최저 기초자산 수익률(%)과 그 시점까지 경로를 붙임."""
    lab = pd.read_parquet(OUT / "labels.parquet", columns=["session", "slot", "underlying", "entry_bar", "exit_bar"])
    lab["session"] = pd.to_datetime(lab["session"])
    c = c.merge(lab, on=["session", "slot", "underlying"], how="left")
    uni = {u.key: u for u in load_universe()}
    paths = []
    for u, g in c.groupby("underlying"):
        sym, inv = (uni[u].proxy, False) if uni[u].proxy else (uni[u].bear, True)
        b = load_bars(sym)
        for i, r in g.iterrows():
            seg = b.loc[r["entry_bar"]:r["exit_bar"]]
            if len(seg) < 2:
                paths.append((i, np.array([])))
                continue
            rel = seg["close"].iloc[1:].to_numpy() / seg["vwap"].iloc[0] - 1
            if inv:
                rel = (1 / (1 + rel) - 1) / abs(uni[u].bear_lev)   # FNGD 경로 → 기초자산 근사
            paths.append((i, rel * 100))
    c["path"] = pd.Series(dict(paths))
    return c


def apply_stop(c, stop, cost):
    c = c.copy()
    out = []
    for _, r in c.iterrows():
        p = r["path"]
        hit = np.where(p <= -stop)[0] if len(p) else []
        if len(hit):
            xs = p[hit[0]] - SLIP
            out.append(leff(r["L"], r["r_e"] if pd.notna(r["r_e"]) else 0.0) * xs - cost)
        else:
            out.append(r["ret"])
    c["ret"] = out
    c["win"] = c["ret"] > 0
    return c


def regime(c, q):
    """전일 S&P500 20일 변동성(spy_vol_20d)이 이전 분기 분포 상위 q 이상일 때만."""
    ds = pd.read_parquet(OUT / "dataset.parquet", columns=["session", "slot", "underlying", "spy_vol_20d"])
    ds["session"] = pd.to_datetime(ds["session"])
    v = ds[ds["underlying"] == "sp500"].drop_duplicates("session")[["session", "spy_vol_20d"]]
    v["q"] = v["session"].dt.to_period("Q")
    thr = {qq: v[v["q"] < qq]["spy_vol_20d"].quantile(1 - q) for qq in v["q"].unique()}
    c = c.merge(v[["session", "spy_vol_20d"]], on="session", how="left")
    return c[c["spy_vol_20d"] >= c["q"].map(thr)]


def asset_select(t, min_n=10):
    """이전 분기까지의 '선별 전' 거래 결과만으로 종목 허용 여부 결정."""
    keep = []
    for qq in sorted(t["q"].unique()):
        past = t[t["q"] < qq].groupby("underlying")["ret"].agg(["mean", "size"])
        ok = past[(past["mean"] > 0) & (past["size"] >= min_n)].index
        cur = t[t["q"] == qq]
        keep.append(cur[cur["underlying"].isin(ok)])
    return pd.concat(keep)


if __name__ == "__main__":
    cost = 0.25
    c, years = candidates(cost)
    c = add_paths(c)
    rows = [summary("기준(상승형만)", month_stop(pick_daily(c)), years)]
    for s in [1.0, 1.5, 2.0]:
        rows.append(summary(f"손절 −{s}%", month_stop(pick_daily(apply_stop(c, s, cost))), years))
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).set_index("규칙").round(3).to_string())
    c.drop(columns=["path"]).to_parquet(OUT / "bt2_candidates.parquet", index=False)
    pd.to_pickle(c, OUT / "bt2_candidates.pkl")
