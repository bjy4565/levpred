"""1배 프록시 일간 수익률 상관 분석 → 중복 기초자산 찾기 (계획서 3장 선정 기준 6)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def returns_from_closes(closes: pd.DataFrame) -> pd.DataFrame:
    """closes: index=날짜, columns=기초자산 key. 일간 수익률(%)."""
    return closes.sort_index().pct_change(fill_method=None).iloc[1:] * 100


def high_corr_pairs(corr: pd.DataFrame, threshold: float = 0.9) -> pd.DataFrame:
    rows = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            c = corr.loc[a, b]
            if pd.notna(c) and c >= threshold:
                rows.append({"a": a, "b": b, "corr": round(float(c), 3)})
    return pd.DataFrame(rows, columns=["a", "b", "corr"]).sort_values("corr", ascending=False, ignore_index=True)


def clusters(corr: pd.DataFrame, threshold: float = 0.9) -> pd.Series:
    """평균 연결 계층 군집. 같은 번호 = 서로 상관이 threshold 이상인 묶음."""
    dist = (1 - corr.fillna(0)).clip(lower=0).to_numpy(copy=True)
    np.fill_diagonal(dist, 0)
    z = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(z, t=1 - threshold, criterion="distance")
    return pd.Series(labels, index=corr.columns, name="cluster").sort_values()
