r"""기준 모델 vs LightGBM 비교 보고서.

- 확률 보정: 각 분기 예측은 '그 이전 분기들의 실제 예측 결과'로만 학습한 isotonic 으로 보정(미래 정보 없음)
- 구간 평가: q05·q95 의 실제 포함률, 구간 점수(interval score), pinball loss. 기준 = 20일 EWMA 변동성 × 정규분포
실행: python scripts\report_models.py
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

import _bootstrap  # noqa: F401

from levpred.config import ROOT
from levpred.evaluate import evaluate

Z = 1.6449


def pinball(q, y, a):
    d = y - q
    return np.mean(np.maximum(a * d, (a - 1) * d))


def interval_score(lo, hi, y, alpha=0.10):
    return np.mean((hi - lo) + 2 / alpha * (lo - y) * (y < lo) + 2 / alpha * (y - hi) * (y > hi))


if __name__ == "__main__":
    out = ROOT / "data" / "processed"
    L = pd.concat([pd.read_parquet(f) for f in sorted((out / "wf_cache" / "lgbm").glob("2*.parquet"))], ignore_index=True)
    B = pd.concat([pd.read_parquet(f) for f in sorted((out / "wf_cache" / "baselines").glob("*.parquet"))], ignore_index=True)
    D = L.merge(B[["session", "slot", "underlying", "p_hist", "mu_hist", "p_prev", "p_logit", "mu_ridge"]],
                on=["session", "slot", "underlying"])
    D["quarter"] = pd.to_datetime(D["session"]).dt.to_period("Q")
    # 롤링 isotonic 보정
    D["p_lgb"] = np.nan
    qs = sorted(D["quarter"].unique())
    for i, q in enumerate(qs):
        m = D["quarter"] == q
        past = D[D["quarter"] < q]
        if len(past) < 20000:
            D.loc[m, "p_lgb"] = D.loc[m, "p_lgb_raw"]
            continue
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(past["p_lgb_raw"], past["up"])
        D.loc[m, "p_lgb"] = iso.predict(D.loc[m, "p_lgb_raw"])
    D["mu_lgb"] = D["q50"]
    D["p_half"] = 0.5
    rows = []
    for name, p, mu in [("0.5 예측", "p_half", None), ("과거 상승 빈도·평균", "p_hist", "mu_hist"), ("전일 방향", "p_prev", None),
                        ("로지스틱·릿지", "p_logit", "mu_ridge"), ("LightGBM(보정 전)", "p_lgb_raw", "mu_lgb"),
                        ("LightGBM(보정 후)", "p_lgb", "mu_lgb")]:
        r = evaluate(D, p, mu)
        r["model"] = name
        rows.append(r)
    rep = pd.DataFrame(rows).set_index("model")
    rep["brier_skill_%"] = (1 - rep["brier"] / rep.loc["0.5 예측", "brier"]) * 100
    print(f"방향·순위 (2019-01~, {len(D):,}개)")
    print(rep[["brier_skill_%", "logloss", "hit", "ic_mean", "ic_t", "mae_x"]].round(4).to_string())

    # 구간 예측
    y = D["x"].to_numpy()
    base_lo = D["mu_hist"] - Z * D["sigma_ref"]
    base_hi = D["mu_hist"] + Z * D["sigma_ref"]
    iv = pd.DataFrame({
        "포함률_목표90%": [np.mean((y >= base_lo) & (y <= base_hi)), np.mean((y >= D["q05"]) & (y <= D["q95"]))],
        "평균폭_%p": [np.mean(base_hi - base_lo), np.mean(D["q95"] - D["q05"])],
        "구간점수(낮을수록좋음)": [interval_score(base_lo, base_hi, y), interval_score(D["q05"], D["q95"], y)],
        "pinball_q05": [pinball(base_lo, y, .05), pinball(D["q05"], y, .05)],
        "pinball_q95": [pinball(base_hi, y, .95), pinball(D["q95"], y, .95)],
    }, index=["기준(EWMA 변동성·정규)", "LightGBM 분위수"])
    print("\n90% 예측 구간")
    print(iv.round(4).to_string())
    gain = (1 - iv.iloc[1]["구간점수(낮을수록좋음)"] / iv.iloc[0]["구간점수(낮을수록좋음)"]) * 100
    print(f"구간점수 개선: {gain:.1f}%")
    # 일별 구간점수 차이의 t값(DM 검정 근사)
    D["is_b"] = (base_hi - base_lo) + 20 * (base_lo - y) * (y < base_lo) + 20 * (y - base_hi) * (y > base_hi)
    D["is_l"] = (D["q95"] - D["q05"]) + 20 * (D["q05"] - y) * (y < D["q05"]) + 20 * (y - D["q95"]) * (y > D["q95"])
    dd = (D["is_b"] - D["is_l"]).groupby(D["session"]).mean()
    print(f"DM 근사 t값(일별 평균 차이): {dd.mean() / (dd.std() / np.sqrt(len(dd))):.1f}  ({len(dd)}거래일)")

    by = []
    for slot, d in D.groupby("slot"):
        r = evaluate(d, "p_lgb", "mu_lgb")
        h = evaluate(d, "p_hist", "mu_hist")
        by.append({"slot": slot, "brier_vs_hist_%": (1 - r["brier"] / h["brier"]) * 100, "ic_lgb": r["ic_mean"], "ic_t": r["ic_t"]})
    print("\n슬롯별(LightGBM 보정 후):")
    print(pd.DataFrame(by).round(3).to_string(index=False))
    imp = pd.concat([pd.read_parquet(f) for f in (out / "wf_cache" / "lgbm").glob("imp_*.parquet")], axis=1).mean(axis=1)
    print("\n중요 변수 상위 10:", ", ".join((imp / imp.sum() * 100).sort_values(ascending=False).head(10).round(1).astype(str).radd(imp.sort_values(ascending=False).head(10).index + " ")))
    D.to_parquet(out / "model_preds.parquet", index=False)
    rep.round(5).to_csv(out / "model_report.csv", encoding="utf-8-sig")
    iv.round(5).to_csv(out / "interval_report.csv", encoding="utf-8-sig")
