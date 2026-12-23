"""날짜순 검증(walk-forward)과 평가 지표 (계획서 11장)."""
from __future__ import annotations

import numpy as np
import pandas as pd

META = {"session", "slot", "underlying", "publish", "entry_bar", "exit_bar", "source", "r_e", "x", "y", "sigma_ref"}


def feature_columns(ds: pd.DataFrame) -> list[str]:
    return [c for c in ds.columns if c not in META]


def load_dataset(path) -> pd.DataFrame:
    ds = pd.read_parquet(path)
    ds = ds.dropna(subset=["x", "y"]).copy()
    ds["session"] = pd.to_datetime(ds["session"])
    ds = ds[ds["session"] >= "2016-03-01"]          # 20일 변수 안정화
    ds["up"] = (ds["x"] > 0).astype(int)
    return ds.reset_index(drop=True)


def walk_forward_periods(ds: pd.DataFrame, start="2019-01-01", freq="QS"):
    """(학습 마감 전날, 테스트 시작, 테스트 끝) 목록. 학습·테스트 사이 공백 1거래일."""
    starts = pd.date_range(start, ds["session"].max(), freq=freq)
    out = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else ds["session"].max() + pd.Timedelta(days=1)
        out.append((s - pd.Timedelta(days=1), s, e))
    return out


# ---------- 지표 ----------
def brier(p, y) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def logloss(p, y) -> float:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def daily_ic(df: pd.DataFrame, score: str, target: str = "x") -> pd.Series:
    """(거래일, 슬롯)마다 기초자산 간 스피어만 순위상관 → 거래일별 평균. 벡터화 계산."""
    d = df[["session", "slot", score, target]].dropna()
    keys = [d["session"], d["slot"]]
    a = d.groupby(keys)[score].rank()
    b = d.groupby(keys)[target].rank()
    t = pd.DataFrame({"session": d["session"], "slot": d["slot"], "a": a, "b": b})
    t["ab"], t["aa"], t["bb"] = t["a"] * t["b"], t["a"] ** 2, t["b"] ** 2
    g = t.groupby(["session", "slot"]).agg(n=("a", "size"), sa=("a", "sum"), sb=("b", "sum"),
                                           sab=("ab", "sum"), saa=("aa", "sum"), sbb=("bb", "sum"))
    g = g[g["n"] >= 5]
    cov = g["sab"] - g["sa"] * g["sb"] / g["n"]
    va = g["saa"] - g["sa"] ** 2 / g["n"]
    vb = g["sbb"] - g["sb"] ** 2 / g["n"]
    ic = (cov / np.sqrt(va * vb)).replace([np.inf, -np.inf], np.nan)
    return ic.groupby(level=0).mean().dropna()


def ic_summary(ic: pd.Series) -> dict:
    n = len(ic)
    m = ic.mean()
    t = m / (ic.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    return {"ic_mean": m, "ic_t": t, "ic_days": n}


def evaluate(df: pd.DataFrame, p_col: str, mu_col: str | None = None) -> dict:
    res = {"n": len(df), "brier": brier(df[p_col], df["up"]), "logloss": logloss(df[p_col], df["up"]),
           "hit": float(((df[p_col] > 0.5) == (df["up"] == 1)).mean())}
    score = mu_col or p_col
    res.update(ic_summary(daily_ic(df, score)))
    if mu_col:
        res["mae_x"] = float(np.mean(np.abs(df[mu_col] - df["x"])))
    return res
