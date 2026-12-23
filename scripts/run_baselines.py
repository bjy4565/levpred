r"""기준 모델 + 로지스틱/릿지 회귀 날짜순 검증(2019~, 분기마다 재학습).

실행: python scripts\run_baselines.py
결과: data/processed/baseline_preds.parquet, baseline_report.csv
"""
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

import _bootstrap  # noqa: F401

from levpred.config import ROOT
from levpred.evaluate import evaluate, feature_columns, load_dataset, walk_forward_periods

CAT = ["slot_id", "asset_id", "group_id", "weekday"]


def design(df, num_cols, scaler=None):
    X = df[num_cols].astype(float).replace([np.inf, -np.inf], np.nan)
    miss = X.isna().astype(float).add_suffix("_na")
    miss = miss.loc[:, [c for c in miss.columns if c.replace("_na", "") in ["ret_since_open", "first30"]]]
    if scaler is None:
        scaler = StandardScaler().fit(X.fillna(X.median()))
    Xs = pd.DataFrame(scaler.transform(X.fillna(0)), columns=num_cols, index=df.index).clip(-5, 5).fillna(0)
    dummies = pd.get_dummies(df[CAT].astype(str), drop_first=False).astype(float)
    return pd.concat([Xs, miss, dummies], axis=1), scaler


if __name__ == "__main__":
    out = ROOT / "data" / "processed"
    ds = load_dataset(out / "dataset.parquet")
    feats = feature_columns(ds)
    num = [c for c in feats if c not in CAT + ["up"]]
    print(f"데이터 {len(ds):,}행, 수치 변수 {len(num)}개")
    cache = out / "wf_cache" / "baselines"
    cache.mkdir(parents=True, exist_ok=True)
    preds = []
    t0 = time.time()
    for train_end, s, e in walk_forward_periods(ds, "2019-01-01", "QS"):
        cf = cache / f"{s:%Y%m}.parquet"
        if cf.exists() and e <= ds["session"].max():   # 끝난 분기는 캐시 재사용(이어서 실행 가능)
            preds.append(pd.read_parquet(cf))
            continue
        tr = ds[ds["session"] <= train_end]
        te = ds[(ds["session"] >= s) & (ds["session"] < e)].copy()
        if te.empty:
            continue
        # 1) 0.5 / 0
        te["p_half"], te["mu_zero"] = 0.5, 0.0
        # 2) 과거 상승 빈도·평균 (기초자산×슬롯)
        g = tr.groupby(["underlying", "slot"]).agg(p_hist=("up", "mean"), mu_hist=("x", "mean")).reset_index()
        te = te.merge(g, on=["underlying", "slot"], how="left")
        # 3) 전일 방향 (기초자산별, 전일 상승/하락일 때의 과거 상승 빈도)
        tr2 = tr.assign(prev_up=(tr["ret_1d"] > 0).astype(int))
        g2 = tr2.groupby(["underlying", "prev_up"]).agg(p_prev=("up", "mean")).reset_index()
        te = te.assign(prev_up=(te["ret_1d"] > 0).astype(int)).merge(g2, on=["underlying", "prev_up"], how="left")
        # 4) 로지스틱(방향) + 릿지(표준화 수익률 y)
        Xtr, sc = design(tr, num)
        Xte, _ = design(te, num, sc)
        Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)
        lr = LogisticRegression(C=0.05, max_iter=300).fit(Xtr, tr["up"])
        te["p_logit"] = lr.predict_proba(Xte)[:, 1]
        rg = Ridge(alpha=100.0).fit(Xtr, tr["y"].clip(-6, 6))
        te["mu_ridge"] = rg.predict(Xte) * te["sigma_ref"]
        keep = te[["session", "slot", "underlying", "x", "up", "p_half", "mu_zero", "p_hist", "mu_hist", "p_prev", "p_logit", "mu_ridge"]]
        keep.to_parquet(cf, index=False)
        preds.append(keep)
        print(f"  테스트 {s:%Y-%m}~ : 학습 {len(tr):,}행, 테스트 {len(te):,}행 ({time.time() - t0:.0f}초)", flush=True)
    P = pd.concat(preds, ignore_index=True)
    P.to_parquet(out / "baseline_preds.parquet", index=False)

    rows = []
    for name, p, mu in [("0.5·0 예측", "p_half", "mu_zero"), ("과거 상승 빈도·평균", "p_hist", "mu_hist"),
                        ("전일 방향", "p_prev", None), ("로지스틱·릿지", "p_logit", "mu_ridge")]:
        d = P.dropna(subset=[p])
        r = evaluate(d, p, mu if mu != "mu_zero" else None)
        r["model"] = name
        rows.append(r)
    rep = pd.DataFrame(rows).set_index("model")
    base = rep.loc["0.5·0 예측", "brier"]
    rep["brier_skill_%"] = (1 - rep["brier"] / base) * 100
    rep.round(5).to_csv(out / "baseline_report.csv", encoding="utf-8-sig")
    print("\n전체(2019-01~):")
    print(rep[["n", "brier", "brier_skill_%", "logloss", "hit", "ic_mean", "ic_t", "mae_x"]].round(4).to_string())
    by = []
    for slot, d in P.groupby("slot"):
        r = evaluate(d, "p_logit", "mu_ridge")
        h = evaluate(d, "p_hist", "mu_hist")
        by.append({"slot": slot, "brier_skill_vs_hist_%": (1 - r["brier"] / h["brier"]) * 100, "ic_ridge": r["ic_mean"], "ic_t": r["ic_t"]})
    print("\n슬롯별(로지스틱·릿지):")
    print(pd.DataFrame(by).round(3).to_string(index=False))
