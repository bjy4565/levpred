r"""v2 리포트: 롤링 스태커(과거 분기 검증 예측으로만 학습) + 신뢰도 상위 적중률 + 연도별 안정성.

- 스태커 입력: logit(p_mkt_lr), logit(p_mkt_lgb), 각각 × beta_i, rel_hat, logit(p_prev/p_hist/p_logit/p_lgb), 슬롯 더미
- beta_i: 이전 분기들의 (종목 x, S&P500 x) 회귀 기울기 — 시점 일치
- '정직한' 선별: 신뢰도 문턱값을 이전 분기 예측 분포에서만 정함 → 연간 신호 수와 적중률 동시 보고
실행: python scripts\report_v2.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import _bootstrap  # noqa: F401

from levpred.config import ROOT
from levpred.evaluate import brier, daily_ic, ic_summary

OUT = ROOT / "data" / "processed"
K = ["session", "slot", "underlying"]
BASE = ["p_prev", "p_hist", "p_logit", "p_lgb"]
COVER = [0.20, 0.10, 0.05, 0.02]


def lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def load():
    v2 = pd.concat([pd.read_parquet(f) for f in sorted((OUT / "wf_cache" / "v2b").glob("*.parquet"))])
    mp = pd.read_parquet(OUT / "model_preds.parquet", columns=K + BASE)
    df = v2.merge(mp, on=K, how="inner")
    df["session"] = pd.to_datetime(df["session"])
    df["quarter"] = df["session"].dt.to_period("Q")
    spx = df[df["underlying"] == "sp500"][["session", "slot", "x"]].rename(columns={"x": "x_spx"})
    return df.merge(spx, on=["session", "slot"], how="left").reset_index(drop=True)


def design(d, beta):
    b = d["underlying"].map(beta).fillna(1.0)
    X = pd.DataFrame({"m_lr": lg(d["p_mkt_lr"]), "m_lgb": lg(d["p_mkt_lgb"])}, index=d.index)
    X["m_lr_b"], X["m_lgb_b"] = X["m_lr"] * b, X["m_lgb"] * b
    X["rel"] = d["rel_hat"]
    for c in BASE:
        X[c] = lg(d[c])
    X = pd.concat([X, pd.get_dummies(d["slot"], prefix="s", dtype=float)], axis=1)
    return X.fillna(0.0)


def stack(df):
    qs = sorted(df["quarter"].unique())
    parts = []
    for i, q in enumerate(qs):
        if i < 4:
            continue
        tr, te = df[df["quarter"] < q], df[df["quarter"] == q].copy()
        t = tr.dropna(subset=["x_spx"])
        beta = t.groupby("underlying").apply(lambda g: np.cov(g["x"], g["x_spx"])[0, 1] / g["x_spx"].var(),
                                             include_groups=False).clip(-3, 3).to_dict()
        Xtr, Xte = design(tr, beta), design(te, beta)
        Xte = Xte.reindex(columns=Xtr.columns, fill_value=0.0)
        m = LogisticRegression(C=0.05, max_iter=1000).fit(Xtr, tr["up"])
        te["p_stack"] = m.predict_proba(Xte)[:, 1]
        b = te["underlying"].map(beta).fillna(1.0)
        te["p_mkt_beta"] = 1 / (1 + np.exp(-lg(te["p_mkt_lr"]) * np.sign(b)))
        parts.append(te)
    return pd.concat(parts, ignore_index=True)


def topk(d, col, frac):
    c = (d[col] - 0.5).abs()
    sel = d[c >= c.quantile(1 - frac)]
    return ((sel[col] > 0.5) == (sel["up"] == 1)).mean(), len(sel)


def honest(d, col, frac):
    """문턱값을 이전 분기들의 예측 분포에서만 정함."""
    rows = []
    qs = sorted(d["quarter"].unique())
    for i, q in enumerate(qs[1:], 1):
        past = (d[d["quarter"] < q][col] - 0.5).abs()
        thr = past.quantile(1 - frac)
        cur = d[d["quarter"] == q]
        rows.append(cur[(cur[col] - 0.5).abs() >= thr])
    sel = pd.concat(rows)
    ev = d[d["quarter"] > qs[0]]
    years = (ev["session"].max() - ev["session"].min()).days / 365.25
    return ((sel[col] > 0.5) == (sel["up"] == 1)).mean(), len(sel) / years

if __name__ == "__main__":
    s = stack(load())
    cols = ["p_hist", "p_prev", "p_logit", "p_lgb", "p_mkt_beta", "p_stack"]
    rows = []
    for c in cols:
        r = {"model": c, "brier_skill_%": (1 - brier(s["up"], s[c]) / brier(s["up"], np.full(len(s), s["up"].mean()))) * 100,
             "hit_all": ((s[c] > 0.5) == (s["up"] == 1)).mean()}
        r["ic"], r["ic_t"] = (lambda z: (z["ic_mean"], z["ic_t"]))(ic_summary(daily_ic(s, c)))
        for f in COVER:
            r[f"top{int(f*100)}%"] = topk(s, c, f)[0]
        h, n = honest(s, c, 0.05)
        r["honest5%_hit"], r["signals/yr"] = h, n
        rows.append(r)
    rep = pd.DataFrame(rows).set_index("model")
    pd.set_option("display.width", 200)
    print(f"평가 구간 {s['session'].min():%Y-%m}~{s['session'].max():%Y-%m}, 예측 {len(s):,}개\n")
    print(rep.round(4).to_string())
    s["year"] = s["session"].dt.year
    yr = pd.DataFrame({c: s.groupby("year").apply(lambda g: topk(g, c, 0.10)[0], include_groups=False)
                       for c in ["p_logit", "p_stack"]})
    print("\n연도별 상위 10% 적중률\n", yr.round(3).to_string())
    sl = s.groupby("slot").apply(lambda g: topk(g, "p_stack", 0.10)[0], include_groups=False)
    print("\n슬롯별 상위 10% 적중률(p_stack)\n", sl.round(3).to_string())
    rep.to_csv(OUT / "v2_report.csv")
    s.to_parquet(OUT / "v2_preds.parquet", index=False)
