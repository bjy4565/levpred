r"""라벨 + 변수 → 학습용 데이터셋 data/processed/dataset.parquet

먼저 build_labels.py 실행. 변수 계산은 levpred.assemble(실시간 예측과 같은 함수).
실행: python scripts\build_features.py
"""
import pandas as pd

import _bootstrap  # noqa: F401

from levpred.assemble import build_feature_frame
from levpred.config import ROOT
from levpred.data.calendar import sessions
from levpred.labels import load_bars

if __name__ == "__main__":
    out_dir = ROOT / "data" / "processed"
    labels = pd.read_parquet(out_dir / "labels.parquet")
    sched = labels[["session", "slot", "publish", "entry_bar", "exit_bar", "early_close"]].drop_duplicates(["session", "slot"])
    print(f"슬롯 {len(sched):,}개")
    feats = build_feature_frame(sched, sessions(), load_bars, log=print)
    ds = labels.merge(feats.drop(columns=["early_close"]), on=["session", "slot", "underlying"], how="left")
    ds["early_close"] = ds["early_close"].astype(int)
    ds["y"] = ds["x"] / ds["sigma_ref"]
    ds.to_parquet(out_dir / "dataset.parquet", index=False)

    feat_cols = [c for c in ds.columns if c not in {"session", "slot", "underlying", "publish", "entry_bar", "exit_bar", "source", "r_e", "x", "y", "sigma_ref"}]
    print(f"\n데이터셋 {len(ds):,}행, 변수 {len(feat_cols)}개")
    miss = ds[feat_cols].isna().mean().sort_values(ascending=False).head(8) * 100
    print("결측 비율 상위(%):\n" + miss.round(1).to_string())
