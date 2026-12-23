r"""v2: 시장 방향 모델 + 종목 간 상대 강도 모델 분리 (날짜순 검증, 분기 재학습, 분기별 캐시).

- 시장 모델: (거래일, 슬롯)당 1행. 타깃 = SPY 상승 여부. 변수 = 시장·자산간·거시·달력
- 상대 모델: 타깃 = (x − 같은 슬롯 25개 평균) / sigma_ref. 변수 = 종목 자체 변수 + 슬롯 내 평균 대비 값
여러 번 실행해도 끝난 분기는 건너뜀. 실행: python scripts\run_v2.py [초 제한]
"""
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import _bootstrap  # noqa: F401

from levpred.config import ROOT
from levpred.evaluate import walk_forward_periods

MACRO = ["vix", "vix_chg5", "vix_z60", "y10_chg1", "y10_chg5", "y2_chg1", "y2_chg5", "dxy_ret5", "dxy_ret20",
         "oil_ret5", "oil_ret20", "curve_2s10s"]
CAL = ["slot_id", "weekday", "month_end", "early_close", "remain_min"]
OWN = ["ret_1d", "ret_5d", "ret_20d", "ma20_gap", "vol_5d", "vol_20d", "ewm_vol", "volu_ratio", "gap_now",
       "ret_since_open", "intra_vol", "cumvol_ratio", "first30", "rel_5d", "rel_20d", "rel_gap"]
CS = ["ret_1d", "ret_5d", "ret_20d", "gap_now", "ret_since_open", "first30", "ma20_gap", "volu_ratio"]
P = dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, feature_fraction=0.7, bagging_fraction=0.7,
         bagging_freq=1, lambda_l2=20.0, verbose=-1, num_threads=4)


def load():
    ds = pd.read_parquet(ROOT / "data" / "processed" / "dataset_v2.parquet")
    ds = ds.dropna(subset=["x", "y"]).copy()
    ds["session"] = pd.to_datetime(ds["session"])
    ds = ds[ds["session"] >= "2016-03-01"].replace([np.inf, -np.inf], np.nan)
    ds["up"] = (ds["x"] > 0).astype(int)
    g = ds.groupby(["session", "slot"])
    for c in CS:
        ds[f"{c}_cs"] = ds[c] - g[c].transform("mean")
    ds["rel_y"] = ((ds["x"] - g["x"].transform("mean")) / ds["sigma_ref"]).clip(-6, 6)
    return ds.reset_index(drop=True)


def market_table(ds):
    mk_cols = [c for c in ds.columns if c.startswith(("spy_", "tlt_", "xle_", "gdx_"))] + MACRO + CAL
    m = ds[ds["underlying"] == "sp500"][["session", "slot", "up"] + mk_cols].rename(columns={"up": "spy_up"})
    return m.reset_index(drop=True), mk_cols


if __name__ == "__main__":
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
    out = ROOT / "data" / "processed"
    cache = out / "wf_cache" / "v2b"
    cache.mkdir(parents=True, exist_ok=True)
    ds = load()
    mk, mk_cols = market_table(ds)
    rel_cols = OWN + [f"{c}_cs" for c in CS] + ["asset_id", "group_id", "slot_id"]
    periods = walk_forward_periods(ds, "2019-01-01", "QS")
    t0, done = time.time(), 0
    for train_end, s, e in periods:
        cf = cache / f"{s:%Y%m}.parquet"
        if cf.exists() and e <= ds["session"].max():
            done += 1
            continue
        if time.time() - t0 > budget:
            break
        # 시장 모델
        mtr, mte = mk[mk["session"] <= train_end], mk[(mk["session"] >= s) & (mk["session"] < e)].copy()
        Xtr, Xte = mtr[mk_cols].fillna(0), mte[mk_cols].fillna(0)
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(C=0.02, max_iter=500).fit(sc.transform(Xtr).clip(-5, 5), mtr["spy_up"])
        mte["p_mkt_lr"] = lr.predict_proba(sc.transform(Xte).clip(-5, 5))[:, 1]
        gm = lgb.train({**P, "objective": "binary"}, lgb.Dataset(mtr[mk_cols], mtr["spy_up"]), 150)
        mte["p_mkt_lgb"] = gm.predict(mte[mk_cols])
        # 상대 모델
        tr, te = ds[ds["session"] <= train_end], ds[(ds["session"] >= s) & (ds["session"] < e)].copy()
        gr = lgb.train({**P, "objective": "regression", "min_data_in_leaf": 1000},
                       lgb.Dataset(tr[rel_cols], tr["rel_y"], categorical_feature=["asset_id", "group_id", "slot_id"]), 200)
        te["rel_hat"] = gr.predict(te[rel_cols])
        res = te[["session", "slot", "underlying", "x", "up", "sigma_ref", "rel_y", "rel_hat"]].merge(
            mte[["session", "slot", "p_mkt_lr", "p_mkt_lgb"]], on=["session", "slot"], how="left")
        res.to_parquet(cf, index=False)
        done += 1
        print(f"  {s:%Y-%m}: 학습 {len(tr):,} ({time.time() - t0:.0f}초)", flush=True)
    print(f"완료 분기 {done}/{len(periods)}")
