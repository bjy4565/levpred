r"""실험: 최근 성능 하락 대응 — 학습 기간/가중치/거시 변수 변형별 로지스틱 비교.

변형:
  full      : 전체 누적 학습, 거시 포함
  win3      : 최근 3년만 학습
  win2      : 최근 2년만 학습
  decay1    : 전체 누적 + 반감기 1년 지수 가중치
  nomacro   : 전체 누적, 거시 제외(기존 로지스틱 재현용)
분기별 캐시 wf_cache/recency/{변형}/YYYYMM.parquet. 실행: python scripts\exp_recency.py [초 제한]
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import _bootstrap  # noqa: F401
from run_baselines import CAT, design
from run_v2 import MACRO

from levpred.config import ROOT
from levpred.evaluate import feature_columns, load_dataset, walk_forward_periods

VARIANTS = ["full", "win3", "win2", "decay1", "nomacro"]

if __name__ == "__main__":
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
    out = ROOT / "data" / "processed"
    ds = load_dataset(out / "dataset_v2.parquet")
    feats = feature_columns(ds)
    num_all = [c for c in feats if c not in CAT + ["up"]]
    t0 = time.time()
    left = 0
    for v in VARIANTS:
        cache = out / "wf_cache" / "recency" / v
        cache.mkdir(parents=True, exist_ok=True)
        num = [c for c in num_all if c not in MACRO] if v == "nomacro" else num_all
        for train_end, s, e in walk_forward_periods(ds, "2020-01-01", "QS"):
            cf = cache / f"{s:%Y%m}.parquet"
            if cf.exists() and e <= ds["session"].max():
                continue
            if time.time() - t0 > budget:
                left += 1
                continue
            tr = ds[ds["session"] <= train_end]
            if v.startswith("win"):
                tr = tr[tr["session"] > train_end - pd.DateOffset(years=int(v[3:]))]
            te = ds[(ds["session"] >= s) & (ds["session"] < e)].copy()
            if te.empty:
                continue
            w = None
            if v == "decay1":
                age = (train_end - tr["session"]).dt.days / 365.25
                w = np.power(0.5, age.to_numpy())
            Xtr, sc = design(tr, num)
            Xte, _ = design(te, num, sc)
            Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)
            lr = LogisticRegression(C=0.05, max_iter=300).fit(Xtr, tr["up"], sample_weight=w)
            te["p"] = lr.predict_proba(Xte)[:, 1]
            te[["session", "slot", "underlying", "x", "up", "p"]].to_parquet(cf, index=False)
            print(f"  {v} {s:%Y-%m} ({time.time() - t0:.0f}초)", flush=True)
    print("남은 작업:", left)
