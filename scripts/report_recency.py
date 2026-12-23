r"""exp_recency 결과 집계: 변형별 전체/상위 k%/정직 5% 적중률, 연도별 상위 10%, 연간 신호 수.
실행: python scripts\report_recency.py
"""
import pandas as pd

import _bootstrap  # noqa: F401
from exp_recency import VARIANTS

from levpred.config import ROOT

OUT = ROOT / "data" / "processed"


def hit(d):
    return ((d["p"] > 0.5) == (d["up"] == 1)).mean()


def top(d, f):
    c = (d["p"] - 0.5).abs()
    return d[c >= c.quantile(1 - f)]


def honest(d, f):
    d = d.assign(q=d["session"].dt.to_period("Q"))
    qs = sorted(d["q"].unique())
    parts = []
    for q in qs[1:]:
        thr = (d[d["q"] < q]["p"] - 0.5).abs().quantile(1 - f)
        cur = d[d["q"] == q]
        parts.append(cur[(cur["p"] - 0.5).abs() >= thr])
    return pd.concat(parts)


if __name__ == "__main__":
    rows, yearly = [], {}
    for v in VARIANTS:
        d = pd.concat(pd.read_parquet(f) for f in sorted((OUT / "wf_cache" / "recency" / v).glob("*.parquet")))
        d["session"] = pd.to_datetime(d["session"])
        d["year"] = d["session"].dt.year
        h = honest(d, 0.05)
        yrs = (h["session"].max() - h["session"].min()).days / 365.25
        rows.append({"variant": v, "hit_all": hit(d), "top10%": hit(top(d, 0.10)), "top5%": hit(top(d, 0.05)),
                     "honest5%": hit(h), "signals/yr": len(h) / yrs,
                     "slots/yr": h.groupby(["session", "slot"]).ngroups / yrs,
                     "2025-26 top10%": hit(top(d[d["year"] >= 2025], 0.10)),
                     "2025-26 honest5%": hit(h[h["year"] >= 2025])})
        yearly[v] = d.groupby("year").apply(lambda g: hit(top(g, 0.10)), include_groups=False)
    rep = pd.DataFrame(rows).set_index("variant")
    print(rep.round(4).to_string())
    print("\n연도별 상위 10% 적중률\n", pd.DataFrame(yearly).round(3).to_string())
    rep.to_csv(OUT / "recency_report.csv")
