r"""dataset.parquet 에 거시 변수를 붙여 dataset_v2.parquet 생성 (계산은 levpred.macro_features).
실행: python scripts\add_macro.py
"""
import pandas as pd

import _bootstrap  # noqa: F401

from levpred.config import ROOT
from levpred.macro_features import macro_table

if __name__ == "__main__":
    out = ROOT / "data" / "processed"
    ds = pd.read_parquet(out / "dataset.parquet")
    ds["session"] = pd.to_datetime(ds["session"])
    macro = macro_table(ds["session"].unique())
    ds = ds.merge(macro, left_on="session", right_index=True, how="left")
    ds.to_parquet(out / "dataset_v2.parquet", index=False)
    print(f"거시 변수 {macro.shape[1]}개 추가, 결측 최대 {ds[macro.columns].isna().mean().max() * 100:.1f}%")
