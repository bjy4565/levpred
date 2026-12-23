r"""LightGBM 분류(상승 확률) + 분위수(q05·q50·q95) 날짜순 검증. 분기마다 재학습, 분기별 캐시.

여러 번 실행해도 끝난 분기는 건너뛴다. 모든 분기가 끝나면 보정·평가 보고서를 출력한다.
실행: python scripts\run_lgbm.py
"""
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from levpred.config import ROOT
from levpred.evaluate import feature_columns, load_dataset, walk_forward_periods

QS = [0.05, 0.5, 0.95]
CAT = ["slot_id", "asset_id", "group_id", "weekday"]
BASE = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.8,
            bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=4)


def fit_predict(tr, te, feats):
    Xtr = tr[feats].replace([np.inf, -np.inf], np.nan)
    Xte = te[feats].replace([np.inf, -np.inf], np.nan)
    out = {}
    clf = lgb.train({**BASE, "objective": "binary"}, lgb.Dataset(Xtr, tr["up"], categorical_feature=CAT), 200)
    out["p_lgb_raw"] = clf.predict(Xte)
    yt = tr["y"].clip(-6, 6)
    for q in QS:
        m = lgb.train({**BASE, "objective": "quantile", "alpha": q}, lgb.Dataset(Xtr, yt, categorical_feature=CAT), 200)
        out[f"q{int(q * 100):02d}"] = m.predict(Xte) * te["sigma_ref"].to_numpy()
    imp = pd.Series(clf.feature_importance("gain"), index=feats)
    return pd.DataFrame(out, index=te.index), imp


if __name__ == "__main__":
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9   # 초 단위 실행 시간 제한(작업 셸용)
    out = ROOT / "data" / "processed"
    cache = out / "wf_cache" / "lgbm"
    cache.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(out / "dataset.parquet")
    feats = [c for c in feature_columns(ds) if c != "up"]
    periods = walk_forward_periods(ds, "2019-01-01", "QS")
    t0 = time.time()
    done = 0
    for train_end, s, e in periods:
        cf = cache / f"{s:%Y%m}.parquet"
        if cf.exists() and e <= ds["session"].max():
            done += 1
            continue
        if time.time() - t0 > budget:
            break
        tr = ds[ds["session"] <= train_end]
        te = ds[(ds["session"] >= s) & (ds["session"] < e)]
        pr, imp = fit_predict(tr, te, feats)
        res = pd.concat([te[["session", "slot", "underlying", "x", "up", "sigma_ref"]], pr], axis=1)
        res.to_parquet(cf, index=False)
        imp.to_frame("gain").to_parquet(cache / f"imp_{s:%Y%m}.parquet")
        done += 1
        print(f"  {s:%Y-%m}: 학습 {len(tr):,} 테스트 {len(te):,} ({time.time() - t0:.0f}초)", flush=True)
    print(f"완료 분기 {done}/{len(periods)}")
    if done < len(periods):
        print("남은 분기가 있습니다. 다시 실행하세요.")
