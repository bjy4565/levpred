r"""기초자산 25개(+SPY) 일간 수익률 상관 분석 → 상관 0.9 이상 쌍과 군집 출력.

먼저 collect_daily.py 를 실행해야 한다.
실행: python scripts\analyze_correlation.py
결과: data/processed/correlation.csv, data/processed/high_corr_pairs.csv
"""
import pandas as pd

import _bootstrap  # noqa: F401

from levpred.analysis.correlation import clusters, high_corr_pairs
from levpred.config import ROOT, load_universe
from levpred.data.alpaca_io import daily_path


def close_series(sym: str) -> pd.Series:
    df = pd.read_parquet(daily_path(sym))
    s = df.set_index(df["timestamp"].dt.tz_convert("America/New_York").dt.date)["close"]
    return s.astype(float)


def underlying_returns(u) -> pd.Series:
    """프록시가 있으면 프록시 수익률, 없으면 레버리지 상품 수익률 ÷ 배수(근사)."""
    if u.proxy:
        return close_series(u.proxy).pct_change(fill_method=None) * 100
    sym, lev = (u.bear, u.bear_lev) if u.bear else (u.bull, u.bull_lev)
    return close_series(sym).pct_change(fill_method=None) * 100 / lev


if __name__ == "__main__":
    universe = load_universe()
    rets = {"spy": close_series("SPY").pct_change(fill_method=None) * 100}
    first = {}
    for u in universe:
        r = underlying_returns(u)
        rets[u.key] = r
        first[u.key] = r.dropna().index.min()
    df = pd.DataFrame(rets).dropna(how="all")
    corr = df.corr(min_periods=250)

    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    corr.round(3).to_csv(out / "correlation.csv", encoding="utf-8-sig")
    pairs = high_corr_pairs(corr.drop(index="spy", columns="spy"))
    pairs.to_csv(out / "high_corr_pairs.csv", index=False, encoding="utf-8-sig")

    print("데이터 시작일:")
    for k, d in sorted(first.items(), key=lambda x: x[1]):
        print(f"  {k:<10} {d}")
    print("\n상관 0.9 이상 쌍:")
    print(pairs.to_string(index=False) if len(pairs) else "  없음")
    cl = clusters(corr.drop(index="spy", columns="spy"))
    groups = cl.groupby(cl).apply(lambda s: list(s.index))
    print("\n같은 묶음(2개 이상):")
    for g in groups:
        if len(g) > 1:
            print("  ", ", ".join(g))
    print(f"\n저장: {out}")
