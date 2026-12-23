r"""슬롯별 라벨 생성 → data/processed/labels.parquet, 식 검증 → product_check.parquet

실행: python scripts\build_labels.py
"""
import pandas as pd

import _bootstrap  # noqa: F401

from levpred.config import ROOT, load_universe
from levpred.labels import product_check, slot_schedule, underlying_labels

if __name__ == "__main__":
    universe = load_universe()
    sched = slot_schedule("2016-01-01")
    print(f"슬롯 일정: {sched['session'].nunique()}거래일, {len(sched)}개 슬롯")
    labels, checks = [], []
    for u in universe:
        lab = underlying_labels(u, sched)
        labels.append(lab)
        checks.append(product_check(u, lab, sched))
        ok = lab["x"].notna().mean() * 100
        print(f"  {u.key:<9} 라벨 {lab['x'].notna().sum():>6,}개 (유효 {ok:5.1f}%) 출처 {lab['source'].iloc[0]}")
    labels = pd.concat(labels, ignore_index=True)
    checks = pd.concat(checks, ignore_index=True)
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(out / "labels.parquet", index=False)
    checks.to_parquet(out / "product_check.parquet", index=False)
    c = checks.dropna()
    c = c.assign(err=(c["R_actual"] - c["R_formula"]).abs())
    summ = c.groupby("product").agg(n=("err", "size"), med_abs_err_pctp=("err", "median"),
                                    corr=("R_actual", lambda s: s.corr(c.loc[s.index, "R_formula"])))
    print("\n식 검증(상품 실제 vs L_eff·x, 2021~):")
    print(summ.round(3).sort_values("med_abs_err_pctp").to_string())
    print(f"\n저장: {out}")
