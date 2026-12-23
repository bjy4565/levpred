import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from levpred.analysis.correlation import clusters, high_corr_pairs, returns_from_closes  # noqa: E402


def make_closes(n=500, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, n)
    other = rng.normal(0, 1, n)
    rets = pd.DataFrame({
        "a": base,
        "b": base + rng.normal(0, 0.1, n),   # a와 거의 같음
        "c": other,                          # 독립
    }) / 100
    return (1 + rets).cumprod() * 100


def test_high_corr_pairs_finds_duplicate():
    corr = returns_from_closes(make_closes()).corr()
    pairs = high_corr_pairs(corr, 0.9)
    assert list(pairs[["a", "b"]].itertuples(index=False, name=None)) == [("a", "b")]


def test_clusters_group_duplicates():
    cl = clusters(returns_from_closes(make_closes()).corr(), 0.9)
    assert cl["a"] == cl["b"] and cl["a"] != cl["c"]
